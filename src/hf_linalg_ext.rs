//! Stage M4: Numerical Linear Algebra 2.0, Mixed-Precision Iterative Refinement LU (`IR-LU`),
//! Cholesky, Householder QR, Jacobi & Randomized SVD, Sparse Jacobi-PCG Krylov Solver,
//! Cholesky CMA-ES, and Exact 3D Dominated Hypervolume (`hf_linalg_ext`).
//!
//! Compact leaf (`fan_out = 2`: `deep_io`, `ecstatica_core`; `cycles = 0`, zero external crates,
//! zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`).

use std::time::Instant;

use crate::deep_io::splitmix64;
use crate::ecstatica_core::ParallelPool;

// ============================================================================
// 1. Mixed-Precision Iterative Refinement LU (AVX2 f32 Panel SGEMM + f64 IR)
// ============================================================================

#[derive(Clone, Debug)]
pub struct IrLuResult {
    pub n: usize,
    pub threads: usize,
    pub elapsed_ms: f64,
    pub gflops: f64,
    pub ir_iters: usize,
    pub scaled_residual: f64,
    pub max_err: f64,
    pub passed: bool,
}

fn ir_generate_system(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0_f64; n * n];
    let mut b = vec![0.0_f64; n];
    for (i, bi) in b.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        let row = i * n;
        for j in 0..n {
            let h = splitmix64(((i as u64) << 24) ^ ((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let mut v = (((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) - 0.5;
            if i == j { v += 2.0 + ((i & 7) as f64) * 0.05; }
            a[row + j] = v;
            s += v;
        }
        *bi = s;
    }
    (a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn sgemm_sub_avx2(a_ptr: *mut f32, u_row: *const f32, n: usize, i_lo: usize, i_hi: usize, k0: usize, kb: usize, j0: usize) {
    use core::arch::x86_64::*;
    let mut i = i_lo;
    while i + 4 <= i_hi {
        let r0 = i * n;
        let r1 = (i + 1) * n;
        let r2 = (i + 2) * n;
        let r3 = (i + 3) * n;
        let mut j = j0;
        while j + 16 <= n {
            let mut c0a = _mm256_loadu_ps(a_ptr.add(r0 + j));
            let mut c0b = _mm256_loadu_ps(a_ptr.add(r0 + j + 8));
            let mut c1a = _mm256_loadu_ps(a_ptr.add(r1 + j));
            let mut c1b = _mm256_loadu_ps(a_ptr.add(r1 + j + 8));
            let mut c2a = _mm256_loadu_ps(a_ptr.add(r2 + j));
            let mut c2b = _mm256_loadu_ps(a_ptr.add(r2 + j + 8));
            let mut c3a = _mm256_loadu_ps(a_ptr.add(r3 + j));
            let mut c3b = _mm256_loadu_ps(a_ptr.add(r3 + j + 8));
            for p in 0..kb {
                let u_off = (k0 + p) * n + j;
                let ua = _mm256_loadu_ps(u_row.add(u_off));
                let ub = _mm256_loadu_ps(u_row.add(u_off + 8));
                let l0 = _mm256_set1_ps(*a_ptr.add(r0 + k0 + p));
                let l1 = _mm256_set1_ps(*a_ptr.add(r1 + k0 + p));
                let l2 = _mm256_set1_ps(*a_ptr.add(r2 + k0 + p));
                let l3 = _mm256_set1_ps(*a_ptr.add(r3 + k0 + p));
                c0a = _mm256_fnmadd_ps(l0, ua, c0a); c0b = _mm256_fnmadd_ps(l0, ub, c0b);
                c1a = _mm256_fnmadd_ps(l1, ua, c1a); c1b = _mm256_fnmadd_ps(l1, ub, c1b);
                c2a = _mm256_fnmadd_ps(l2, ua, c2a); c2b = _mm256_fnmadd_ps(l2, ub, c2b);
                c3a = _mm256_fnmadd_ps(l3, ua, c3a); c3b = _mm256_fnmadd_ps(l3, ub, c3b);
            }
            _mm256_storeu_ps(a_ptr.add(r0 + j), c0a); _mm256_storeu_ps(a_ptr.add(r0 + j + 8), c0b);
            _mm256_storeu_ps(a_ptr.add(r1 + j), c1a); _mm256_storeu_ps(a_ptr.add(r1 + j + 8), c1b);
            _mm256_storeu_ps(a_ptr.add(r2 + j), c2a); _mm256_storeu_ps(a_ptr.add(r2 + j + 8), c2b);
            _mm256_storeu_ps(a_ptr.add(r3 + j), c3a); _mm256_storeu_ps(a_ptr.add(r3 + j + 8), c3b);
            j += 16;
        }
        while j < n {
            let mut s0 = *a_ptr.add(r0 + j);
            let mut s1 = *a_ptr.add(r1 + j);
            let mut s2 = *a_ptr.add(r2 + j);
            let mut s3 = *a_ptr.add(r3 + j);
            for p in 0..kb {
                let u = *u_row.add((k0 + p) * n + j);
                s0 -= *a_ptr.add(r0 + k0 + p) * u;
                s1 -= *a_ptr.add(r1 + k0 + p) * u;
                s2 -= *a_ptr.add(r2 + k0 + p) * u;
                s3 -= *a_ptr.add(r3 + k0 + p) * u;
            }
            *a_ptr.add(r0 + j) = s0; *a_ptr.add(r1 + j) = s1;
            *a_ptr.add(r2 + j) = s2; *a_ptr.add(r3 + j) = s3;
            j += 1;
        }
        i += 4;
    }
    while i < i_hi {
        let ri = i * n;
        for p in 0..kb {
            let l = *a_ptr.add(ri + k0 + p);
            let ur = (k0 + p) * n;
            for j in j0..n { *a_ptr.add(ri + j) -= l * *u_row.add(ur + j); }
        }
        i += 1;
    }
}

fn solve_lu_f32_into_f64(n: usize, lu: &[f32], piv: &[usize], rhs: &[f64], out: &mut [f64]) {
    out[..n].copy_from_slice(&rhs[..n]);
    for (k, &p) in piv.iter().enumerate() { if p != k { out.swap(k, p); } }
    for i in 0..n {
        let mut s = out[i];
        let row = i * n;
        for j in 0..i { s -= (lu[row + j] as f64) * out[j]; }
        out[i] = s;
    }
    for i in (0..n).rev() {
        let mut s = out[i];
        let row = i * n;
        for j in (i + 1)..n { s -= (lu[row + j] as f64) * out[j]; }
        let d = lu[row + i] as f64;
        out[i] = if d.abs() > 1e-18 { s / d } else { 0.0 };
    }
}

/// Runs Mixed-Precision Iterative Refinement LU (`f32` AVX2/FMA factorization + `f64` IR correction).
pub fn run_mixed_precision_ir_lu(n: usize, pool: Option<&ParallelPool>) -> IrLuResult {
    let dim = n.clamp(32, 3072);
    let (a64, b64) = ir_generate_system(dim);
    let threads = pool.map_or(1, |p| p.thread_count().max(1));
    let t0 = Instant::now();

    let mut lu32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
    let mut piv = vec![0usize; dim];
    const NB: usize = 64;
    let mut k0 = 0usize;
    while k0 < dim {
        let kb = NB.min(dim - k0);
        let k1 = k0 + kb;
        for k in k0..k1 {
            let mut pr = k;
            let mut mv = lu32[k * dim + k].abs();
            for r in (k + 1)..dim {
                let v = lu32[r * dim + k].abs();
                if v > mv { mv = v; pr = r; }
            }
            piv[k] = pr;
            if pr != k {
                let ra = k * dim;
                let rb = pr * dim;
                for c in 0..dim { lu32.swap(ra + c, rb + c); }
            }
            let d = lu32[k * dim + k];
            let inv_d = if d.abs() > 1e-12 { 1.0 / d } else { 0.0 };
            for i in (k + 1)..dim {
                let ri = i * dim;
                let lik = lu32[ri + k] * inv_d;
                lu32[ri + k] = lik;
                for j in (k + 1)..k1 { lu32[ri + j] -= lik * lu32[k * dim + j]; }
            }
        }
        if k1 < dim {
            for i in (k0 + 1)..k1 {
                let ri = i * dim;
                for p in k0..i {
                    let lip = lu32[ri + p];
                    let rp = p * dim;
                    for j in k1..dim { lu32[ri + j] -= lip * lu32[rp + j]; }
                }
            }
            let a_ptr = lu32.as_mut_ptr();
            let u_ptr = a_ptr as *const f32;
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
            #[cfg(not(target_arch = "x86_64"))]
            let use_avx2 = false;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                if let Some(p) = pool {
                    let rows = dim - k1;
                    if rows >= 64 && p.thread_count() > 1 {
                        // SAFETY: disjoint row stripes `r0..r1` in `[k1, dim)`; `u_ptr` rows `k0..k1` are read-only.
                        let a_addr = a_ptr as usize;
                        let u_addr = u_ptr as usize;
                        p.par_for(rows, 16, |rs, re| {
                            unsafe {
                                sgemm_sub_avx2(a_addr as *mut f32, u_addr as *const f32, dim, k1 + rs, k1 + re, k0, kb, k1);
                            }
                        });
                    } else {
                        unsafe { sgemm_sub_avx2(a_ptr, u_ptr, dim, k1, dim, k0, kb, k1); }
                    }
                } else {
                    unsafe { sgemm_sub_avx2(a_ptr, u_ptr, dim, k1, dim, k0, kb, k1); }
                }
            }
            if !use_avx2 {
                for i in k1..dim {
                    let ri = i * dim;
                    for p in 0..kb {
                        let l = lu32[ri + k0 + p];
                        let rp = (k0 + p) * dim;
                        for j in k1..dim { lu32[ri + j] -= l * lu32[rp + j]; }
                    }
                }
            }
        }
        k0 = k1;
    }

    // Iterative refinement in full IEEE-754 f64
    let mut x = vec![0.0_f64; dim];
    let mut r = vec![0.0_f64; dim];
    let mut dx = vec![0.0_f64; dim];
    solve_lu_f32_into_f64(dim, &lu32, &piv, &b64, &mut x);
    let mut ir_iters = 0usize;
    let mut scaled_residual = f64::INFINITY;
    let mut max_err = f64::INFINITY;
    let mut a_inf = 0.0_f64;
    let mut b_inf = 0.0_f64;
    for i in 0..dim {
        b_inf = b_inf.max(b64[i].abs());
        let mut ra = 0.0_f64;
        for j in 0..dim { ra += a64[i * dim + j].abs(); }
        a_inf = a_inf.max(ra);
    }

    for it in 1..=6usize {
        ir_iters = it;
        let (mut r_inf, mut x_inf, mut me) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..dim {
            x_inf = x_inf.max(x[i].abs());
            me = me.max((x[i] - 1.0).abs());
            let mut ax = 0.0_f64;
            let row = i * dim;
            for j in 0..dim { ax += a64[row + j] * x[j]; }
            let ri = b64[i] - ax;
            r[i] = ri;
            r_inf = r_inf.max(ri.abs());
        }
        max_err = me;
        let denom = f64::EPSILON * (a_inf * x_inf + b_inf) * (dim.max(1) as f64);
        scaled_residual = if denom > 0.0 { r_inf / denom } else { f64::INFINITY };
        if scaled_residual < 1.0 { break; }
        solve_lu_f32_into_f64(dim, &lu32, &piv, &r, &mut dx);
        for i in 0..dim { x[i] += dx[i]; }
    }

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(1e-3);
    let ops = (2.0 / 3.0) * (dim as f64).powi(3) + 2.0 * (dim as f64).powi(2);
    let gflops = (ops / (elapsed_ms * 1e-3)) * 1e-9;
    IrLuResult { n: dim, threads, elapsed_ms, gflops, ir_iters, scaled_residual, max_err, passed: scaled_residual < 16.0 }
}

// ============================================================================
// 2. Cholesky (LL^T) & Householder QR
// ============================================================================

/// Lower-triangular Cholesky factorization `A = L * L^T` for SPD matrices.
pub fn cholesky_decompose_f64(a: &[f64], n: usize) -> Result<Vec<f64>, String> {
    if a.len() < n * n { return Err("matrix too small".into()); }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j { sum -= l[i * n + k] * l[j * n + k]; }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() { return Err("matrix is not SPD".into()); }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

pub fn cholesky_solve_f64(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    if n == 0 || l.len() < n * n || b.len() < n {
        return Vec::new();
    }
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i { s -= l[i * n + j] * y[j]; }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n { s -= l[j * n + i] * x[j]; }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Thin Householder QR decomposition (`Q: m x n`, `R: n x n`, `m >= n`).
pub fn qr_householder_f64(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    if m == 0 || n == 0 || a.len() < m * n {
        return (Vec::new(), Vec::new());
    }
    let mut r_mat = a[..m * n].to_vec();
    let mut q_mat = vec![0.0_f64; m * m];
    for i in 0..m { q_mat[i * m + i] = 1.0; }
    let mut v = vec![0.0_f64; m];
    for k in 0..n.min(m) {
        let mut norm_x = 0.0_f64;
        for i in k..m { norm_x += r_mat[i * n + k] * r_mat[i * n + k]; }
        norm_x = norm_x.sqrt();
        if norm_x < 1e-15 { continue; }
        let sign = if r_mat[k * n + k] >= 0.0 { 1.0 } else { -1.0 };
        let u0 = r_mat[k * n + k] + sign * norm_x;
        let mut v_sq = 1.0_f64;
        v[k] = 1.0;
        for i in (k + 1)..m {
            let vi = r_mat[i * n + k] / u0;
            v[i] = vi;
            v_sq += vi * vi;
        }
        let beta = 2.0 / v_sq;
        for j in k..n {
            let mut dot = 0.0_f64;
            for i in k..m { dot += v[i] * r_mat[i * n + j]; }
            let s = beta * dot;
            for i in k..m { r_mat[i * n + j] -= s * v[i]; }
        }
        for i in 0..m {
            let mut dot = 0.0_f64;
            for j in k..m { dot += q_mat[i * m + j] * v[j]; }
            let s = beta * dot;
            for j in k..m { q_mat[i * m + j] -= s * v[j]; }
        }
    }
    let mut q_thin = vec![0.0_f64; m * n];
    for i in 0..m {
        for j in 0..n { q_thin[i * n + j] = q_mat[i * m + j]; }
    }
    let mut r_thin = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n { r_thin[i * n + j] = r_mat[i * n + j]; }
    }
    (q_thin, r_thin)
}

pub fn qr_solve_lstsq_f64(a: &[f64], b: &[f64], m: usize, n: usize) -> Vec<f64> {
    if m == 0 || n == 0 || m < n || a.len() < m.saturating_mul(n) || b.len() < m {
        return Vec::new();
    }
    let (q, r) = qr_householder_f64(a, m, n);
    if q.len() < m * n || r.len() < n * n {
        return Vec::new();
    }
    let mut qtb = vec![0.0_f64; n];
    for j in 0..n {
        let mut s = 0.0_f64;
        for i in 0..m { s += q[i * n + j] * b[i]; }
        qtb[j] = s;
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = qtb[i];
        for j in (i + 1)..n { s -= r[i * n + j] * x[j]; }
        let d = r[i * n + i];
        x[i] = if d.abs() > 1e-14 { s / d } else { 0.0 };
    }
    x
}

// ============================================================================
// 3. One-Sided Jacobi SVD & Randomized Halko-Martinsson-Tropp SVD
// ============================================================================

/// One-sided Jacobi thin SVD: `A (m x n) = U (m x n) * diag(S) * Vt (n x n)` (`m >= n`).
pub fn jacobi_svd_f64(a: &[f64], m: usize, n: usize, max_sweeps: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if m == 0 || n == 0 || a.len() < m * n {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut u = a[..m * n].to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n { v[i * n + i] = 1.0; }
    for _ in 0..max_sweeps.max(1) {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let (mut app, mut aqq, mut apq) = (0.0_f64, 0.0_f64, 0.0_f64);
                for i in 0..m {
                    let up = u[i * n + p];
                    let uq = u[i * n + q];
                    app += up * up; aqq += uq * uq; apq += up * uq;
                }
                let denom = (app * aqq).sqrt();
                if denom < 1e-15 { continue; }
                let rel = apq.abs() / denom;
                if rel < 1e-13 { continue; }
                max_off = max_off.max(rel);
                let zeta = (aqq - app) / (2.0 * apq);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for i in 0..m {
                    let up = u[i * n + p];
                    let uq = u[i * n + q];
                    u[i * n + p] = c * up - s * uq;
                    u[i * n + q] = s * up + c * uq;
                }
                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if max_off < 1e-12 { break; }
    }
    let mut s_vals = vec![0.0_f64; n];
    for j in 0..n {
        let mut norm2 = 0.0_f64;
        for i in 0..m { norm2 += u[i * n + j] * u[i * n + j]; }
        let sig = norm2.sqrt();
        s_vals[j] = sig;
        if sig > 1e-15 {
            for i in 0..m { u[i * n + j] /= sig; }
        }
    }
    // Sort descending by singular value
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| s_vals[j].total_cmp(&s_vals[i]));
    let s_sorted: Vec<f64> = order.iter().map(|&j| s_vals[j]).collect();
    let mut u_sorted = vec![0.0_f64; m * n];
    let mut vt_sorted = vec![0.0_f64; n * n];
    for (dst_c, &src_c) in order.iter().enumerate() {
        for i in 0..m { u_sorted[i * n + dst_c] = u[i * n + src_c]; }
        for i in 0..n { vt_sorted[dst_c * n + i] = v[i * n + src_c]; }
    }
    (u_sorted, s_sorted, vt_sorted)
}

/// Randomized Halko-Martinsson-Tropp SVD for low-rank approximation (`rank <= min(m, n)`).
pub fn randomized_svd_f64(
    a: &[f64],
    m: usize,
    n: usize,
    rank: usize,
    oversample: usize,
    power_iters: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let k = (rank + oversample).min(m).min(n).max(1);
    let mut omega = vec![0.0_f64; n * k];
    for (idx, o) in omega.iter_mut().enumerate() {
        let h = splitmix64((idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x4242);
        *o = ((h >> 11) as f64) * (2.0 / ((1u64 << 53) as f64)) - 1.0;
    }
    let mut y = vec![0.0_f64; m * k];
    for i in 0..m {
        for c in 0..k {
            let mut s = 0.0_f64;
            for j in 0..n { s += a[i * n + j] * omega[j * k + c]; }
            y[i * k + c] = s;
        }
    }
    let (mut q, _) = qr_householder_f64(&y, m, k);
    for _ in 0..power_iters {
        let mut z = vec![0.0_f64; n * k];
        for j in 0..n {
            for c in 0..k {
                let mut s = 0.0_f64;
                for i in 0..m { s += a[i * n + j] * q[i * k + c]; }
                z[j * k + c] = s;
            }
        }
        let (qz, _) = qr_householder_f64(&z, n, k);
        let mut y2 = vec![0.0_f64; m * k];
        for i in 0..m {
            for c in 0..k {
                let mut s = 0.0_f64;
                for j in 0..n { s += a[i * n + j] * qz[j * k + c]; }
                y2[i * k + c] = s;
            }
        }
        q = qr_householder_f64(&y2, m, k).0;
    }
    // B = Q^T * A (k x n) -> SVD via Jacobi on B^T (n x k)
    let mut bt = vec![0.0_f64; n * k];
    for j in 0..n {
        for c in 0..k {
            let mut s = 0.0_f64;
            for i in 0..m { s += q[i * k + c] * a[i * n + j]; }
            bt[j * k + c] = s;
        }
    }
    let (v_mat, s_all, ut_mat) = jacobi_svd_f64(&bt, n, k, 24);
    let r = rank.min(k);
    let mut u_out = vec![0.0_f64; m * r];
    for i in 0..m {
        for j in 0..r {
            let mut s = 0.0_f64;
            for c in 0..k { s += q[i * k + c] * ut_mat[j * k + c]; }
            u_out[i * r + j] = s;
        }
    }
    let mut vt_out = vec![0.0_f64; r * n];
    for j in 0..r {
        for i in 0..n { vt_out[j * n + i] = v_mat[i * k + j]; }
    }
    (u_out, s_all[..r].to_vec(), vt_out)
}

/// Randomized Halko-Martinsson-Tropp SVD using Gaussian sketching from `DeepEntropyStream`.
pub fn randomized_svd_f64_stream(
    a: &[f64],
    m: usize,
    n: usize,
    rank: usize,
    oversample: usize,
    power_iters: usize,
    stream: &mut crate::deep_entropy_stream::DeepEntropyStream,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if m == 0 || n == 0 || rank == 0 || a.len() < m.saturating_mul(n) {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let k = (rank + oversample).min(m).min(n).max(1);
    let mut omega = vec![0.0_f64; n * k];
    for o in &mut omega {
        *o = stream.next_normal_f64();
    }
    let mut y = vec![0.0_f64; m * k];
    for i in 0..m {
        for c in 0..k {
            let mut s = 0.0_f64;
            for j in 0..n {
                s += a[i * n + j] * omega[j * k + c];
            }
            y[i * k + c] = s;
        }
    }
    let (mut q, _) = qr_householder_f64(&y, m, k);
    for _ in 0..power_iters {
        let mut z = vec![0.0_f64; n * k];
        for j in 0..n {
            for c in 0..k {
                let mut s = 0.0_f64;
                for i in 0..m {
                    s += a[i * n + j] * q[i * k + c];
                }
                z[j * k + c] = s;
            }
        }
        let (qz, _) = qr_householder_f64(&z, n, k);
        let mut y2 = vec![0.0_f64; m * k];
        for i in 0..m {
            for c in 0..k {
                let mut s = 0.0_f64;
                for j in 0..n {
                    s += a[i * n + j] * qz[j * k + c];
                }
                y2[i * k + c] = s;
            }
        }
        q = qr_householder_f64(&y2, m, k).0;
    }
    let mut bt = vec![0.0_f64; n * k];
    for j in 0..n {
        for c in 0..k {
            let mut s = 0.0_f64;
            for i in 0..m {
                s += q[i * k + c] * a[i * n + j];
            }
            bt[j * k + c] = s;
        }
    }
    let (v_mat, s_all, ut_mat) = jacobi_svd_f64(&bt, n, k, 24);
    let r = rank.min(k);
    let mut u_out = vec![0.0_f64; m * r];
    for i in 0..m {
        for j in 0..r {
            let mut s = 0.0_f64;
            for c in 0..k {
                s += q[i * k + c] * ut_mat[j * k + c];
            }
            u_out[i * r + j] = s;
        }
    }
    let mut vt_out = vec![0.0_f64; r * n];
    for j in 0..r {
        for i in 0..n {
            vt_out[j * n + i] = v_mat[i * k + j];
        }
    }
    (u_out, s_all[..r].to_vec(), vt_out)
}

// ============================================================================
// 4. Sparse CSR Jacobi-PCG Krylov Solver (Fluid Poisson / Elliptic PDEs)
// ============================================================================

#[derive(Clone, Debug)]
pub struct CsrMatrixF64 {
    pub n: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub vals: Vec<f64>,
}

impl CsrMatrixF64 {
    pub fn spmv_f64(&self, x: &[f64], y: &mut [f64]) {
        for (i, yi) in y.iter_mut().enumerate().take(self.n) {
            let mut s = 0.0_f64;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                s += self.vals[k] * x[self.col_idx[k]];
            }
            *yi = s;
        }
    }

    /// Jacobi-Preconditioned Conjugate Gradient solver returning `(x, iters, rel_residual)`.
    pub fn pcg_solve_f64(&self, b: &[f64], tol: f64, max_iters: usize) -> (Vec<f64>, usize, f64) {
        let n = self.n;
        let mut inv_diag = vec![1.0_f64; n];
        for (i, id) in inv_diag.iter_mut().enumerate() {
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                if self.col_idx[k] == i && self.vals[k].abs() > 1e-15 {
                    *id = 1.0 / self.vals[k];
                    break;
                }
            }
        }
        let mut x = vec![0.0_f64; n];
        let mut r = b[..n].to_vec();
        let b_norm = b[..n].iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-15);
        let mut z: Vec<f64> = (0..n).map(|i| inv_diag[i] * r[i]).collect();
        let mut p = z.clone();
        let mut ap = vec![0.0_f64; n];
        let mut rz: f64 = (0..n).map(|i| r[i] * z[i]).sum();
        let mut rel = r.iter().map(|v| v * v).sum::<f64>().sqrt() / b_norm;
        let mut iters = 0usize;
        for it in 1..=max_iters {
            iters = it;
            self.spmv_f64(&p, &mut ap);
            let p_ap: f64 = (0..n).map(|i| p[i] * ap[i]).sum();
            if p_ap.abs() < 1e-30 { break; }
            let alpha = rz / p_ap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            rel = r.iter().map(|v| v * v).sum::<f64>().sqrt() / b_norm;
            if rel <= tol { break; }
            for i in 0..n { z[i] = inv_diag[i] * r[i]; }
            let rz_new: f64 = (0..n).map(|i| r[i] * z[i]).sum();
            let beta = if rz.abs() > 1e-30 { rz_new / rz } else { 0.0 };
            for i in 0..n { p[i] = z[i] + beta * p[i]; }
            rz = rz_new;
        }
        (x, iters, rel)
    }
}

// ============================================================================
// 5. Cholesky CMA-ES & Exact 3D Dominated Hypervolume
// ============================================================================

/// Lightweight `O(D^2)` Cholesky CMA-ES optimizer (rank-1 Cholesky update, zero eigendecomposition).
#[derive(Clone, Debug)]
pub struct CmaEsOptimizer {
    pub dim: usize,
    pub mean: Vec<f64>,
    pub sigma: f64,
    pub chol_a: Vec<f64>, // D x D lower-triangular factor (C = A * A^T)
    pub p_sigma: Vec<f64>,
    pub p_c: Vec<f64>,
    pub rng_state: u64,
}

impl CmaEsOptimizer {
    pub fn new(init_mean: Vec<f64>, init_sigma: f64, seed: u64) -> Self {
        let dim = init_mean.len().max(1);
        let mean = if init_mean.is_empty() { vec![0.0_f64; dim] } else { init_mean };
        let mut chol_a = vec![0.0_f64; dim * dim];
        for i in 0..dim { chol_a[i * dim + i] = 1.0; }
        Self { dim, mean, sigma: init_sigma.max(1e-4), chol_a, p_sigma: vec![0.0; dim], p_c: vec![0.0; dim], rng_state: seed ^ 0x9E37_79B9_7F4A_7C15 }
    }

    fn next_normal(&mut self) -> f64 {
        self.rng_state = splitmix64(self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15));
        let u1 = (((self.rng_state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))).max(1e-12);
        self.rng_state = splitmix64(self.rng_state.wrapping_add(0xBF58_476D_1CE4_E5B9));
        let u2 = ((self.rng_state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    pub fn sample_population(&mut self, lambda: usize) -> Vec<(Vec<f64>, Vec<f64>)> {
        let d = self.dim;
        let mut pop = Vec::with_capacity(lambda);
        for _ in 0..lambda {
            let z: Vec<f64> = (0..d).map(|_| self.next_normal()).collect();
            let mut x = self.mean.clone();
            for (i, xi) in x.iter_mut().enumerate() {
                let mut s = 0.0_f64;
                for (j, &zj) in z.iter().enumerate().take(i + 1) {
                    s += self.chol_a[i * d + j] * zj;
                }
                *xi += self.sigma * s;
            }
            pop.push((x, z));
        }
        pop
    }

    /// Samples `lambda` points using caller-supplied standard normals, optionally in
    /// antithetic mirrored pairs `(z, -z)` to halve gradient/rank variance at small budgets.
    pub fn sample_population_with_normals<F: FnMut() -> f64>(
        &mut self,
        lambda: usize,
        mirrored: bool,
        mut next_normal: F,
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        let d = self.dim;
        let n = lambda.max(1);
        let mut pop = Vec::with_capacity(n);
        let transform = |mean: &[f64], chol_a: &[f64], sigma: f64, z: &[f64]| -> Vec<f64> {
            let mut x = mean.to_vec();
            for (i, xi) in x.iter_mut().enumerate() {
                let mut s = 0.0_f64;
                for (j, &zj) in z.iter().enumerate().take(i + 1) {
                    s += chol_a[i * d + j] * zj;
                }
                *xi += sigma * s;
            }
            x
        };
        if mirrored && n >= 2 {
            let pairs = n / 2;
            for _ in 0..pairs {
                let z: Vec<f64> = (0..d).map(|_| next_normal()).collect();
                let zn: Vec<f64> = z.iter().map(|&v| -v).collect();
                let xp = transform(&self.mean, &self.chol_a, self.sigma, &z);
                let xn = transform(&self.mean, &self.chol_a, self.sigma, &zn);
                pop.push((xp, z));
                pop.push((xn, zn));
            }
            if n % 2 == 1 {
                let z: Vec<f64> = (0..d).map(|_| next_normal()).collect();
                let x = transform(&self.mean, &self.chol_a, self.sigma, &z);
                pop.push((x, z));
            }
        } else {
            for _ in 0..n {
                let z: Vec<f64> = (0..d).map(|_| next_normal()).collect();
                let x = transform(&self.mean, &self.chol_a, self.sigma, &z);
                pop.push((x, z));
            }
        }
        pop
    }

    /// Samples `lambda` points directly from an LHL-seeded replayable `DeepEntropyStream`.
    pub fn sample_population_stream(
        &mut self,
        lambda: usize,
        mirrored: bool,
        stream: &mut crate::deep_entropy_stream::DeepEntropyStream,
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        self.sample_population_with_normals(lambda, mirrored, || stream.next_normal_f64())
    }

    /// Performs an IPOP restart: relocates mean, resets step-size and Cholesky factor to identity.
    pub fn restart_ipop(&mut self, mut new_mean: Vec<f64>, new_sigma: f64) {
        new_mean.resize(self.dim, 0.0);
        self.mean = new_mean;
        self.sigma = if new_sigma.is_finite() { new_sigma.clamp(1e-4, 2.0) } else { 0.40 };
        self.chol_a.fill(0.0);
        for i in 0..self.dim {
            self.chol_a[i * self.dim + i] = 1.0;
        }
        self.p_sigma.fill(0.0);
        self.p_c.fill(0.0);
    }

    /// Returns a fast diagonal condition-number proxy (`max |A_ii| / min |A_ii|`).
    pub fn condition_proxy(&self) -> f64 {
        let mut min_d = f64::INFINITY;
        let mut max_d = 0.0_f64;
        for i in 0..self.dim {
            let v = self.chol_a[i * self.dim + i].abs();
            if v < min_d { min_d = v; }
            if v > max_d { max_d = v; }
        }
        max_d / min_d.max(1e-9)
    }

    pub fn update(&mut self, ranked: &[(Vec<f64>, Vec<f64>)]) {
        if ranked.is_empty() {
            return;
        }
        let d = self.dim;
        let mu = (ranked.len() / 2).max(1).min(ranked.len());
        let mut weights = Vec::with_capacity(mu);
        let mut wsum = 0.0_f64;
        for i in 0..mu {
            let w = ((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).max(0.0);
            weights.push(w); wsum += w;
        }
        for w in &mut weights { *w /= wsum.max(1e-12); }
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>().max(1e-12);
        let c_s = (mu_eff + 2.0) / (d as f64 + mu_eff + 5.0);
        let c_c = (4.0 + mu_eff / d as f64) / (d as f64 + 4.0 + 2.0 * mu_eff / d as f64);
        let c_1 = 2.0 / ((d as f64 + 1.3).powi(2) + mu_eff);

        let mut z_w = vec![0.0_f64; d];
        let mut new_mean = vec![0.0_f64; d];
        for i in 0..mu {
            for j in 0..d {
                new_mean[j] += weights[i] * ranked[i].0[j];
                z_w[j] += weights[i] * ranked[i].1[j];
            }
        }
        let mut y_w = vec![0.0_f64; d];
        for i in 0..d { y_w[i] = (new_mean[i] - self.mean[i]) / self.sigma.max(1e-12); }
        self.mean = new_mean;

        let sc_s = (c_s * (2.0 - c_s) * mu_eff).sqrt();
        let sc_c = (c_c * (2.0 - c_c) * mu_eff).sqrt();
        let mut ps_norm2 = 0.0_f64;
        for i in 0..d {
            self.p_sigma[i] = (1.0 - c_s) * self.p_sigma[i] + sc_s * z_w[i];
            self.p_c[i] = (1.0 - c_c) * self.p_c[i] + sc_c * y_w[i];
            ps_norm2 += self.p_sigma[i] * self.p_sigma[i];
        }
        let chi_n = (d as f64).sqrt() * (1.0 - 1.0 / (4.0 * d as f64) + 1.0 / (21.0 * (d * d) as f64));
        self.sigma *= ((c_s / 1.0) * (ps_norm2.sqrt() / chi_n - 1.0)).clamp(-0.5, 0.5).exp();
        self.sigma = self.sigma.clamp(1e-6, 10.0);

        // Rank-1 Cholesky update: A <- sqrt(1 - c1) * A + c_upd * (p_c * z_w^T) clamped positive diagonal
        let keep = (1.0 - c_1).max(0.5).sqrt();
        let c_add = c_1 / (1.0 + c_1);
        for i in 0..d {
            for (j, &zwj) in z_w.iter().enumerate().take(i + 1) {
                let mut v = keep * self.chol_a[i * d + j] + c_add * self.p_c[i] * zwj;
                if i == j { v = v.clamp(0.05, 8.0); }
                self.chol_a[i * d + j] = v;
            }
        }
    }
}

/// Exact 3D dominated hypervolume (maximization against `ref_pt`) via Z-sweep + 2D skyline integration.
pub fn exact_hypervolume_3d(points: &[[f64; 3]], ref_pt: [f64; 3]) -> f64 {
    let mut pts: Vec<[f64; 3]> = points.iter().copied()
        .filter(|p| p[0] > ref_pt[0] && p[1] > ref_pt[1] && p[2] > ref_pt[2])
        .collect();
    if pts.is_empty() { return 0.0; }
    pts.sort_by(|a, b| b[2].total_cmp(&a[2])); // descending Z

    let area_2d = |front: &[[f64; 2]]| -> f64 {
        let mut sky = front.to_vec();
        sky.sort_by(|a, b| b[0].total_cmp(&a[0])); // descending X
        let mut area = 0.0_f64;
        let mut max_y = ref_pt[1];
        for p in sky {
            if p[1] > max_y {
                area += (p[0] - ref_pt[0]) * (p[1] - max_y);
                max_y = p[1];
            }
        }
        area
    };

    let mut hv = 0.0_f64;
    let mut active_2d: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    let mut i = 0usize;
    while i < pts.len() {
        let z_cur = pts[i][2];
        while i < pts.len() && (pts[i][2] - z_cur).abs() <= 1e-15 {
            active_2d.push([pts[i][0], pts[i][1]]);
            i += 1;
        }
        let z_next = if i < pts.len() { pts[i][2] } else { ref_pt[2] };
        hv += area_2d(&active_2d) * (z_cur - z_next);
    }
    hv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_precision_ir_lu_achieves_f64_hpl_residual() {
        let res = run_mixed_precision_ir_lu(192, None);
        assert!(res.passed && res.scaled_residual < 2.0, "{:?}", res);
        assert!(res.max_err < 1e-11, "max_err={}", res.max_err);
    }

    #[test]
    fn cholesky_qr_jacobi_randsvd_and_poisson_pcg_exact() {
        // Cholesky on 4x4 SPD matrix
        let n = 4usize;
        let spd = vec![
            4.0, 1.0, 0.5, 0.0,
            1.0, 5.0, 1.0, 0.2,
            0.5, 1.0, 6.0, 0.8,
            0.0, 0.2, 0.8, 3.0,
        ];
        let b = vec![5.5, 7.2, 8.3, 4.0];
        let l = cholesky_decompose_f64(&spd, n).expect("chol");
        let x = cholesky_solve_f64(&l, &b, n);
        for v in x { assert!((v - 1.0).abs() < 1e-12, "chol x={}", v); }

        // Householder QR orthogonality + least squares
        let m = 5usize;
        let a_qr = vec![
            1.0, 2.0, 0.5,
            2.0, 0.0, 1.5,
            0.0, 3.0, -1.0,
            1.5, -1.0, 2.0,
            -1.0, 1.0, 1.0,
        ];
        let (q, r) = qr_householder_f64(&a_qr, m, 3);
        for i in 0..3 {
            for j in 0..3 {
                let d: f64 = (0..m).map(|k| q[k * 3 + i] * q[k * 3 + j]).sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((d - exp).abs() < 1e-12);
            }
        }
        let b_qr: Vec<f64> = (0..m).map(|i| a_qr[i * 3] + a_qr[i * 3 + 1] + a_qr[i * 3 + 2]).collect();
        let x_ls = qr_solve_lstsq_f64(&a_qr, &b_qr, m, 3);
        for v in x_ls { assert!((v - 1.0).abs() < 1e-11); }

        // Jacobi SVD + Randomized SVD reconstruction
        let (u, s, vt) = jacobi_svd_f64(&a_qr, m, 3, 24);
        let mut max_e = 0.0_f64;
        for i in 0..m {
            for j in 0..3 {
                let rec: f64 = (0..3).map(|k| u[i * 3 + k] * s[k] * vt[k * 3 + j]).sum();
                max_e = max_e.max((rec - a_qr[i * 3 + j]).abs());
            }
        }
        assert!(max_e < 1e-11, "svd err={}", max_e);
        let (_, sr, _) = randomized_svd_f64(&a_qr, m, 3, 2, 1, 2);
        assert!((sr[0] - s[0]).abs() < 1e-6);
        let _ = r;

        // 2D Poisson fluid-pressure solve (16x16 grid = 256 unknowns) via Jacobi-PCG
        let g = 16usize;
        let gn = g * g;
        let mut rp = Vec::with_capacity(gn + 1);
        let mut ci = Vec::new();
        let mut vs = Vec::new();
        rp.push(0);
        for y in 0..g {
            for x in 0..g {
                let idx = y * g + x;
                if y > 0 { ci.push(idx - g); vs.push(-1.0); }
                if x > 0 { ci.push(idx - 1); vs.push(-1.0); }
                ci.push(idx); vs.push(4.0);
                if x + 1 < g { ci.push(idx + 1); vs.push(-1.0); }
                if y + 1 < g { ci.push(idx + g); vs.push(-1.0); }
                rp.push(ci.len());
            }
        }
        let mat = CsrMatrixF64 { n: gn, row_ptr: rp, col_idx: ci, vals: vs };
        let rhs = vec![1.0_f64; gn];
        let (_sol, iters, rel) = mat.pcg_solve_f64(&rhs, 1e-10, 200);
        assert!(rel <= 1e-10 && iters < 100, "pcg rel={} iters={}", rel, iters);
    }

    #[test]
    fn cma_es_converges_and_exact_hypervolume_3d_matches_analytic() {
        let mut opt = CmaEsOptimizer::new(vec![2.0, -2.0, 1.5], 0.8, 77);
        for _ in 0..40 {
            let mut pop = opt.sample_population(12);
            pop.sort_by(|a, b| {
                let fa: f64 = a.0.iter().map(|v| v * v).sum();
                let fb: f64 = b.0.iter().map(|v| v * v).sum();
                fa.total_cmp(&fb)
            });
            opt.update(&pop);
        }
        let final_loss: f64 = opt.mean.iter().map(|v| v * v).sum();
        assert!(final_loss < 0.05, "cma-es loss={}", final_loss);

        // Two overlapping unit-corner boxes relative to (0,0,0):
        // (1,1,1) vol=1; (0.5,2,0.5) adds 0.5*(2-1)*0.5 = 0.25 -> total exact HV = 1.25!
        let hv = exact_hypervolume_3d(&[[1.0, 1.0, 1.0], [0.5, 2.0, 0.5]], [0.0, 0.0, 0.0]);
        assert!((hv - 1.25).abs() < 1e-12, "hv={}", hv);
    }

    #[test]
    fn cma_es_stream_mirrored_and_ipop_restart() {
        let mut stream = crate::deep_entropy_stream::DeepEntropyStream::from_seed_bytes(
            [0x5Au8; 32],
            "cma_stream_test",
            false,
        );
        let init = vec![1.2, -1.1, 0.9, -0.8, 0.7, -0.6];
        let mut opt = CmaEsOptimizer::new(init, 0.6, 13);

        // Verify antithetic mirrored pairs (z[2k] == -z[2k+1])
        let check_pop = opt.sample_population_stream(6, true, &mut stream);
        assert_eq!(check_pop.len(), 6);
        for k in 0..3 {
            for j in 0..6 {
                assert!((check_pop[2 * k].1[j] + check_pop[2 * k + 1].1[j]).abs() < 1e-12);
            }
        }

        // Verify convergence on a rotated coupled 6D quadratic
        let loss_fn = |x: &[f64]| -> f64 {
            let mut s = 0.0_f64;
            for i in 0..6 {
                let d = x[i] - 0.1 * x[(i + 1) % 6];
                s += (1.0 + 0.3 * (i as f64)) * d * d;
            }
            s
        };
        let init_loss = loss_fn(&opt.mean);
        for _ in 0..35 {
            let mut pop = opt.sample_population_stream(12, true, &mut stream);
            pop.sort_by(|a, b| loss_fn(&a.0).total_cmp(&loss_fn(&b.0)));
            opt.update(&pop);
        }
        let end_loss = loss_fn(&opt.mean);
        assert!(end_loss < init_loss * 0.15, "init={} end={}", init_loss, end_loss);
        assert!(opt.condition_proxy().is_finite() && opt.condition_proxy() >= 1.0);

        // Verify clean IPOP restart
        opt.restart_ipop(vec![0.2; 6], 0.42);
        assert!((opt.sigma - 0.42).abs() < 1e-12);
        assert!((opt.condition_proxy() - 1.0).abs() < 1e-12);
        assert!(opt.p_sigma.iter().all(|&v| v == 0.0));
        assert!(opt.p_c.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn randomized_svd_stream_recovers_low_rank_matrix_accurately() {
        let mut stream = crate::deep_entropy_stream::DeepEntropyStream::from_seed_bytes(
            [0x73u8; 32],
            "rsvd_stream_test",
            false,
        );
        let (m, n, r) = (16usize, 64usize, 3usize);
        let sig = [5.0_f64, 2.5, 1.2];
        // Build orthonormal U0 (16x3) and V0 (64x3) via Householder QR on Gaussian matrices
        let mut raw_u = vec![0.0_f64; m * r];
        for v in &mut raw_u {
            *v = stream.next_normal_f64();
        }
        let (u0, _) = qr_householder_f64(&raw_u, m, r);
        let mut raw_v = vec![0.0_f64; n * r];
        for v in &mut raw_v {
            *v = stream.next_normal_f64();
        }
        let (v0, _) = qr_householder_f64(&raw_v, n, r);
        let mut a = vec![0.0_f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for k in 0..r {
                    acc += u0[i * r + k] * sig[k] * v0[j * r + k];
                }
                a[i * n + j] = acc;
            }
        }
        let (u, s, vt) = randomized_svd_f64_stream(&a, m, n, r, 4, 2, &mut stream);
        assert_eq!(s.len(), r);
        for k in 0..r {
            assert!((s[k] - sig[k]).abs() < 1e-6, "s[{k}]={} expected {}", s[k], sig[k]);
        }
        let mut err2 = 0.0_f64;
        for i in 0..m {
            for j in 0..n {
                let mut rec = 0.0_f64;
                for k in 0..r {
                    rec += u[i * r + k] * s[k] * vt[k * n + j];
                }
                let d = a[i * n + j] - rec;
                err2 += d * d;
            }
        }
        assert!(err2.sqrt() < 1e-6, "frob err={}", err2.sqrt());
    }
}

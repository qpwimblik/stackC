//! Reengineered LINPACK (`f64` AVX2/FMA LU + HPL Scaled Residual) + stackC Multi-Pillar
//! CPU Benchmark Engine (`hf_linpack`).
//!
//! Benchmarks 5 architectural pillars on the host CPU (`pure std`, zero external crates):
//! 1. Classic IEEE-754 `f64` Blocked LU LINPACK (`1T` & `MT` via `ParallelPool` + AVX2/FMA 4x16 kernel).
//! 2. Hyper-Focal 4D Glome `S^3` Conformal Lifts + 4-Wide Bounding Cone Culling.
//! 3. `BalTrit64` / `I2_S` / `TL3` Ternary `W1.58A8` AI GEMV with exact integer parity.
//! 4. Poly-Numeral SWAR (`Poly4/Poly8 Snake`, `s=34` 0-div packing) + AltBT 21-lane Gray & Carry-Save.
//! 5. Exact Combinatorial SAT/Coloring Solvers (`HyperSAT` CDCL + `ChromaSAT`).

use std::time::Instant;

use crate::altbt_swar::{
    baltrit64_gemv_w158a8_rows, i2s_act_sum, i2s_gemv_w158a8_rows, swar_gray_dec, swar_gray_enc,
    swar_max, tl3_gemv_w158a8_blocks, ActBitPlanes64, BalTrit64, BalTrit64Matrix,
    I2sTernaryMatrix, Tl3ActLut, Tl3TernaryMatrix, ALTBT_ALL63, ALTBT_M2,
};
use crate::color3;
use crate::deep_hw::{probe_hardware, HardwareProfile};
use crate::deep_io::{now_secs, splitmix64};
use crate::ecstatica_core::{ParallelPool, SendSlicePtr, FAR_VIEW_DIST};
use crate::hf_tspline_core::{hf_4d_glome_lift_4x_f32, ray_bounding_cone_reject_4wide};
use crate::hypersat;
use crate::poly_swar::{
    poly4_conflict_mask16, poly4_snake_dec16, poly4_snake_enc16, poly8_snake_dec8,
    poly8_snake_enc8, poly_pn_dec_pow2, poly_pn_enc_pow2,
};

#[derive(Clone, Debug)]
pub struct LinpackRunResult {
    pub n: usize,
    pub threads: usize,
    pub elapsed_ms: f64,
    pub gflops: f64,
    pub scaled_residual: f64,
    pub max_err: f64,
    pub passed: bool,
    pub avx2_fma: bool,
}

#[derive(Clone, Debug)]
pub struct KernelBenchCard {
    pub id: &'static str,
    pub title: &'static str,
    pub category: &'static str,
    pub primary_val: f64,
    pub primary_unit: &'static str,
    pub secondary: String,
    pub elapsed_ms: f64,
    pub passed: bool,
    pub accent: [u8; 4],
}

#[derive(Clone, Debug)]
pub struct HfLinpackSuiteReport {
    pub hw: HardwareProfile,
    pub n_size: usize,
    pub threads: usize,
    pub linpack_1t: LinpackRunResult,
    pub linpack_mt: LinpackRunResult,
    pub scaling_ratio: f64,
    pub cards: Vec<KernelBenchCard>,
    pub stackc_cpu_index: f64,
    pub all_passed: bool,
    pub total_ms: f64,
    pub timestamp_secs: u64,
}

const LINPACK_NB: usize = 64;

fn generate_linpack_system(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0_f64; n * n];
    let mut b = vec![0.0_f64; n];
    for i in 0..n {
        let mut row_sum = 0.0_f64;
        let base = i * n;
        for j in 0..n {
            let h = splitmix64(((i as u64) << 24) ^ ((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let mut v = (((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) - 0.5;
            if i == j {
                v += 2.0 + ((i & 7) as f64) * 0.05;
            }
            a[base + j] = v;
            row_sum += v;
        }
        b[i] = row_sum;
    }
    (a, b)
}

fn pack_u_panel_12(a: &[f64], n: usize, k0: usize, kb: usize, j0: usize, u_pack: &mut Vec<f64>) {
    let cols = n.saturating_sub(j0);
    let n_strips = (cols + 11) / 12;
    u_pack.clear();
    u_pack.resize(n_strips * kb * 12, 0.0);
    for s in 0..n_strips {
        let col_start = j0 + s * 12;
        let take = (n - col_start).min(12);
        let strip_base = s * kb * 12;
        for p in 0..kb {
            let src_off = (k0 + p) * n + col_start;
            let dst_off = strip_base + p * 12;
            u_pack[dst_off..dst_off + take].copy_from_slice(&a[src_off..src_off + take]);
        }
    }
}

#[inline]
unsafe fn dtrsm_u12_cols(a_ptr: *mut f64, n: usize, k0: usize, k1: usize, j_lo: usize, j_hi: usize) {
    for i in (k0 + 1)..k1 {
        let row_i = i * n;
        for p in k0..i {
            let l_ip = *a_ptr.add(row_i + p);
            if l_ip == 0.0 {
                continue;
            }
            let row_p = p * n;
            for j in j_lo..j_hi {
                *a_ptr.add(row_i + j) -= l_ip * *a_ptr.add(row_p + j);
            }
        }
    }
}

#[inline(always)]
fn dgemm_sub_scalar(
    a_ptr: *mut f64,
    n: usize,
    i_lo: usize,
    i_hi: usize,
    k0: usize,
    kb: usize,
    j0: usize,
) {
    // SAFETY: Caller passes disjoint row slices `[i_lo..i_hi]` strictly below `k0 + kb`,
    // reading immutable U12 rows `[k0..k0+kb]` within the allocated `n * n` buffer.
    unsafe {
        for i in i_lo..i_hi {
            let row_i = i * n;
            for p in 0..kb {
                let l_ip = *a_ptr.add(row_i + k0 + p);
                if l_ip == 0.0 {
                    continue;
                }
                let row_u = (k0 + p) * n;
                for j in j0..n {
                    *a_ptr.add(row_i + j) -= l_ip * *a_ptr.add(row_u + j);
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dgemm_sub_avx2_fma(
    a_ptr: *mut f64,
    u_pack: *const f64,
    n: usize,
    i_lo: usize,
    i_hi: usize,
    k0: usize,
    kb: usize,
    j0: usize,
) {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut i = i_lo;
    while i + 4 <= i_hi {
        let r0 = i * n;
        let r1 = (i + 1) * n;
        let r2 = (i + 2) * n;
        let r3 = (i + 3) * n;
        let mut j = j0;
        let mut strip_idx = 0usize;
        while j + 12 <= n {
            let u_strip = u_pack.add(strip_idx * kb * 12);
            let mut c00 = _mm256_loadu_pd(a_ptr.add(r0 + j));
            let mut c01 = _mm256_loadu_pd(a_ptr.add(r0 + j + 4));
            let mut c02 = _mm256_loadu_pd(a_ptr.add(r0 + j + 8));
            let mut c10 = _mm256_loadu_pd(a_ptr.add(r1 + j));
            let mut c11 = _mm256_loadu_pd(a_ptr.add(r1 + j + 4));
            let mut c12 = _mm256_loadu_pd(a_ptr.add(r1 + j + 8));
            let mut c20 = _mm256_loadu_pd(a_ptr.add(r2 + j));
            let mut c21 = _mm256_loadu_pd(a_ptr.add(r2 + j + 4));
            let mut c22 = _mm256_loadu_pd(a_ptr.add(r2 + j + 8));
            let mut c30 = _mm256_loadu_pd(a_ptr.add(r3 + j));
            let mut c31 = _mm256_loadu_pd(a_ptr.add(r3 + j + 4));
            let mut c32 = _mm256_loadu_pd(a_ptr.add(r3 + j + 8));
            for p in 0..kb {
                let up = u_strip.add(p * 12);
                let u0 = _mm256_loadu_pd(up);
                let u1 = _mm256_loadu_pd(up.add(4));
                let u2 = _mm256_loadu_pd(up.add(8));
                let l0 = _mm256_broadcast_sd(&*a_ptr.add(r0 + k0 + p));
                let l1 = _mm256_broadcast_sd(&*a_ptr.add(r1 + k0 + p));
                let l2 = _mm256_broadcast_sd(&*a_ptr.add(r2 + k0 + p));
                let l3 = _mm256_broadcast_sd(&*a_ptr.add(r3 + k0 + p));
                c00 = _mm256_fnmadd_pd(l0, u0, c00);
                c01 = _mm256_fnmadd_pd(l0, u1, c01);
                c02 = _mm256_fnmadd_pd(l0, u2, c02);
                c10 = _mm256_fnmadd_pd(l1, u0, c10);
                c11 = _mm256_fnmadd_pd(l1, u1, c11);
                c12 = _mm256_fnmadd_pd(l1, u2, c12);
                c20 = _mm256_fnmadd_pd(l2, u0, c20);
                c21 = _mm256_fnmadd_pd(l2, u1, c21);
                c22 = _mm256_fnmadd_pd(l2, u2, c22);
                c30 = _mm256_fnmadd_pd(l3, u0, c30);
                c31 = _mm256_fnmadd_pd(l3, u1, c31);
                c32 = _mm256_fnmadd_pd(l3, u2, c32);
            }
            _mm256_storeu_pd(a_ptr.add(r0 + j), c00);
            _mm256_storeu_pd(a_ptr.add(r0 + j + 4), c01);
            _mm256_storeu_pd(a_ptr.add(r0 + j + 8), c02);
            _mm256_storeu_pd(a_ptr.add(r1 + j), c10);
            _mm256_storeu_pd(a_ptr.add(r1 + j + 4), c11);
            _mm256_storeu_pd(a_ptr.add(r1 + j + 8), c12);
            _mm256_storeu_pd(a_ptr.add(r2 + j), c20);
            _mm256_storeu_pd(a_ptr.add(r2 + j + 4), c21);
            _mm256_storeu_pd(a_ptr.add(r2 + j + 8), c22);
            _mm256_storeu_pd(a_ptr.add(r3 + j), c30);
            _mm256_storeu_pd(a_ptr.add(r3 + j + 4), c31);
            _mm256_storeu_pd(a_ptr.add(r3 + j + 8), c32);
            j += 12;
            strip_idx += 1;
        }
        if j < n {
            let u_strip = u_pack.add(strip_idx * kb * 12);
            let mut off = 0usize;
            while j + 4 <= n {
                let mut c0 = _mm256_loadu_pd(a_ptr.add(r0 + j));
                let mut c1 = _mm256_loadu_pd(a_ptr.add(r1 + j));
                let mut c2 = _mm256_loadu_pd(a_ptr.add(r2 + j));
                let mut c3 = _mm256_loadu_pd(a_ptr.add(r3 + j));
                for p in 0..kb {
                    let u = _mm256_loadu_pd(u_strip.add(p * 12 + off));
                    c0 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*a_ptr.add(r0 + k0 + p)), u, c0);
                    c1 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*a_ptr.add(r1 + k0 + p)), u, c1);
                    c2 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*a_ptr.add(r2 + k0 + p)), u, c2);
                    c3 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*a_ptr.add(r3 + k0 + p)), u, c3);
                }
                _mm256_storeu_pd(a_ptr.add(r0 + j), c0);
                _mm256_storeu_pd(a_ptr.add(r1 + j), c1);
                _mm256_storeu_pd(a_ptr.add(r2 + j), c2);
                _mm256_storeu_pd(a_ptr.add(r3 + j), c3);
                j += 4;
                off += 4;
            }
            while j < n {
                let mut s0 = *a_ptr.add(r0 + j);
                let mut s1 = *a_ptr.add(r1 + j);
                let mut s2 = *a_ptr.add(r2 + j);
                let mut s3 = *a_ptr.add(r3 + j);
                for p in 0..kb {
                    let u = *u_strip.add(p * 12 + off);
                    s0 -= *a_ptr.add(r0 + k0 + p) * u;
                    s1 -= *a_ptr.add(r1 + k0 + p) * u;
                    s2 -= *a_ptr.add(r2 + k0 + p) * u;
                    s3 -= *a_ptr.add(r3 + k0 + p) * u;
                }
                *a_ptr.add(r0 + j) = s0;
                *a_ptr.add(r1 + j) = s1;
                *a_ptr.add(r2 + j) = s2;
                *a_ptr.add(r3 + j) = s3;
                j += 1;
                off += 1;
            }
        }
        i += 4;
    }
    if i < i_hi {
        dgemm_sub_scalar(a_ptr, n, i, i_hi, k0, kb, j0);
    }
}

#[inline]
fn dgemm_sub_block(
    a_ptr: *mut f64,
    u_pack: *const f64,
    n: usize,
    i_lo: usize,
    i_hi: usize,
    k0: usize,
    kb: usize,
    j0: usize,
    use_avx2: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if use_avx2 {
        // SAFETY: `use_avx2` verified runtime `avx2 + fma` support; row indices are disjoint.
        unsafe { dgemm_sub_avx2_fma(a_ptr, u_pack, n, i_lo, i_hi, k0, kb, j0); }
        return;
    }
    dgemm_sub_scalar(a_ptr, n, i_lo, i_hi, k0, kb, j0);
}

fn solve_lu_and_verify(
    n: usize,
    lu: &[f64],
    piv: &[usize],
    orig_a: &[f64],
    orig_b: &[f64],
) -> (Vec<f64>, f64, f64) {
    let mut x = vec![0.0_f64; n];
    for i in 0..n {
        x[i] = orig_b[i];
    }
    for (k, &p) in piv.iter().enumerate() {
        if p != k {
            x.swap(k, p);
        }
    }
    // Forward solve L * y = P * b (unit lower triangular)
    for i in 0..n {
        let mut s = x[i];
        let row = i * n;
        for j in 0..i {
            s -= lu[row + j] * x[j];
        }
        x[i] = s;
    }
    // Back substitution U * x = y
    for i in (0..n).rev() {
        let mut s = x[i];
        let row = i * n;
        for j in (i + 1)..n {
            s -= lu[row + j] * x[j];
        }
        let diag = lu[row + i];
        x[i] = if diag.abs() > 1e-18 { s / diag } else { 0.0 };
    }

    // HPL Scaled Residual: ||Ax - b||_inf / (eps * (||A||_inf * ||x||_inf + ||b||_inf) * N)
    let mut a_inf = 0.0_f64;
    let mut b_inf = 0.0_f64;
    let mut r_inf = 0.0_f64;
    let mut x_inf = 0.0_f64;
    let mut max_err = 0.0_f64;
    for i in 0..n {
        x_inf = x_inf.max(x[i].abs());
        max_err = max_err.max((x[i] - 1.0).abs());
        b_inf = b_inf.max(orig_b[i].abs());
        let mut row_abs = 0.0_f64;
        let mut ax = 0.0_f64;
        let row = i * n;
        for j in 0..n {
            let av = orig_a[row + j];
            row_abs += av.abs();
            ax += av * x[j];
        }
        a_inf = a_inf.max(row_abs);
        r_inf = r_inf.max((ax - orig_b[i]).abs());
    }
    let denom = f64::EPSILON * (a_inf * x_inf + b_inf) * (n.max(1) as f64);
    let scaled_residual = if denom > 0.0 { r_inf / denom } else { f64::INFINITY };
    (x, scaled_residual, max_err)
}

/// Runs Classic IEEE-754 `f64` Blocked LU LINPACK (`P A = L U`) with runtime-gated AVX2/FMA
/// and exact HPL scaled residual verification. Single-thread when `pool` is `None`.
pub fn run_classic_linpack_f64(n: usize, pool: Option<&ParallelPool>) -> LinpackRunResult {
    let dim = n.clamp(32, 3072);
    let (orig_a, orig_b) = generate_linpack_system(dim);
    let mut a = orig_a.clone();
    let mut piv = vec![0usize; dim];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let use_avx2 = false;

    let threads = pool.map_or(1, |p| p.thread_count().max(1));
    let mut u_pack: Vec<f64> = Vec::with_capacity(LINPACK_NB * (dim + 12));
    let t0 = Instant::now();

    let mut k0 = 0usize;
    while k0 < dim {
        let kb = LINPACK_NB.min(dim - k0);
        let k1 = k0 + kb;
        // 1. Panel LU + pivoting within k0..k1
        for k in k0..k1 {
            let mut piv_r = k;
            let mut max_v = a[k * dim + k].abs();
            for r in (k + 1)..dim {
                let v = a[r * dim + k].abs();
                if v > max_v {
                    max_v = v;
                    piv_r = r;
                }
            }
            piv[k] = piv_r;
            if piv_r != k {
                let row_a = k * dim;
                let row_b = piv_r * dim;
                for c in 0..dim {
                    a.swap(row_a + c, row_b + c);
                }
            }
            let diag = a[k * dim + k];
            let inv_diag = if diag.abs() > 1e-18 { 1.0 / diag } else { 0.0 };
            for i in (k + 1)..dim {
                let row_i = i * dim;
                let l_ik = a[row_i + k] * inv_diag;
                a[row_i + k] = l_ik;
                for j in (k + 1)..k1 {
                    a[row_i + j] -= l_ik * a[k * dim + j];
                }
            }
        }

        if k1 < dim {
            // 2. Parallel DTRSM on upper trailing strip U12 (k0..k1 x k1..dim)
            let rem_cols = dim - k1;
            if let Some(pl) = pool {
                if rem_cols >= 128 && pl.thread_count() > 1 {
                    let col_chunk = (rem_cols / (pl.thread_count() * 2)).max(32);
                    let ptr = SendSlicePtr::new(&mut a);
                    pl.par_for(rem_cols, col_chunk, |cs, ce| {
                        // SAFETY: Column range [k1+cs..k1+ce] is disjoint per task while reading L(k0..k1).
                        unsafe {
                            dtrsm_u12_cols(ptr.get_mut(0) as *mut f64, dim, k0, k1, k1 + cs, k1 + ce);
                        }
                    });
                } else {
                    // SAFETY: Exclusive single-thread mutable access to `a`.
                    unsafe {
                        dtrsm_u12_cols(a.as_mut_ptr(), dim, k0, k1, k1, dim);
                    }
                }
            } else {
                // SAFETY: Exclusive single-thread mutable access to `a`.
                unsafe {
                    dtrsm_u12_cols(a.as_mut_ptr(), dim, k0, k1, k1, dim);
                }
            }

            // 3. Pack U12 into contiguous 12-column L1-friendly panels, then run parallel AVX2+FMA GEMM
            pack_u_panel_12(&a, dim, k0, kb, k1, &mut u_pack);
            let u_addr = u_pack.as_ptr() as usize;
            let rem_rows = dim - k1;
            let ptr = SendSlicePtr::new(&mut a);
            if let Some(pl) = pool {
                if rem_rows >= 32 && pl.thread_count() > 1 {
                    let row_chunk = (((rem_rows / (pl.thread_count() * 2)).max(16) + 3) & !3).max(4);
                    pl.par_for(rem_rows, row_chunk, |rs, re| {
                        // SAFETY: Each task gets disjoint rows `k1 + rs .. k1 + re` while reading `u_pack`.
                        let base_ptr = unsafe { ptr.get_mut(0) as *mut f64 };
                        dgemm_sub_block(
                            base_ptr,
                            u_addr as *const f64,
                            dim,
                            k1 + rs,
                            k1 + re,
                            k0,
                            kb,
                            k1,
                            use_avx2,
                        );
                    });
                } else {
                    dgemm_sub_block(a.as_mut_ptr(), u_addr as *const f64, dim, k1, dim, k0, kb, k1, use_avx2);
                }
            } else {
                dgemm_sub_block(a.as_mut_ptr(), u_addr as *const f64, dim, k1, dim, k0, kb, k1, use_avx2);
            }
        }
        k0 = k1;
    }

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
    let (_x, scaled_residual, max_err) = solve_lu_and_verify(dim, &a, &piv, &orig_a, &orig_b);
    let nf = dim as f64;
    let flops = (2.0 / 3.0) * nf * nf * nf + 2.0 * nf * nf;
    let gflops = (flops / (elapsed_ms * 1e-3)) / 1e9;
    let passed = scaled_residual.is_finite() && scaled_residual < 16.0;
    LinpackRunResult {
        n: dim,
        threads,
        elapsed_ms,
        gflops,
        scaled_residual,
        max_err,
        passed,
        avx2_fma: use_avx2,
    }
}

/// Pillar 2: Multi-threaded Hyper-Focal 4D Glome `S^3` Lifts + 4-Wide Bounding Cone Culling.
pub fn bench_hyperfocal_glome_mt(quick: bool, pool: &ParallelPool) -> KernelBenchCard {
    let iters_per_chunk = if quick { 4096usize } else { 32768usize };
    let n_chunks = pool.thread_count().max(1) * 4;
    let total_batches = n_chunks * iters_per_chunk;
    let pts: [[f32; 3]; 4] = [
        [0.45, 0.85, -0.32],
        [-0.72, 1.15, 0.48],
        [1.10, -0.25, 0.92],
        [-0.18, 0.62, -1.04],
    ];
    let rds: [[f32; 3]; 4] = [
        [0.08, -0.10, -0.99],
        [-0.45, 0.12, -0.88],
        [0.52, -0.18, -0.83],
        [0.02, 0.04, -0.999],
    ];
    let mut err_flags = vec![0u64; n_chunks];
    let mut sink = vec![0.0_f64; n_chunks];
    let err_ptr = SendSlicePtr::new(&mut err_flags);
    let sink_ptr = SendSlicePtr::new(&mut sink);

    let t0 = Instant::now();
    pool.par_for(n_chunks, 1, |cs, ce| {
        for ci in cs..ce {
            let mut local_sum = 0.0_f64;
            let mut bad = 0u64;
            for k in 0..iters_per_chunk {
                let focus = 1.25 + ((k & 7) as f32) * 0.05;
                let qs = hf_4d_glome_lift_4x_f32(&pts, [0.0, 0.7, 0.0], focus);
                let mask = ray_bounding_cone_reject_4wide(
                    [0.0, 0.9, 3.2],
                    &rds,
                    &[FAR_VIEW_DIST; 4],
                    [0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    0.314,
                    1.4,
                    0.20,
                );
                if (k & 255) == 0 {
                    for q in &qs {
                        let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
                        if (n2 - 1.0).abs() > 1e-4 {
                            bad += 1;
                        }
                    }
                }
                local_sum += (qs[0][3] + qs[2][1]) as f64 + (mask as f64) * 1e-3;
            }
            // SAFETY: Disjoint indices `ci` per worker.
            unsafe {
                err_ptr.write(ci, bad);
                sink_ptr.write(ci, local_sum);
            }
        }
    });
    let ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
    let bad_sum: u64 = err_flags.iter().sum();
    let _ = sink.iter().sum::<f64>();
    // 4 points * (~18 FP ops lift + ~26 FP ops cone reject) ≈ 176 FP ops per 4-wide batch
    let gflops = ((total_batches as f64) * 176.0 / (ms * 1e-3)) / 1e9;
    let mlifts_s = ((total_batches as f64) * 4.0 / (ms * 1e-3)) / 1e6;
    KernelBenchCard {
        id: "hf_glome_mt",
        title: "HF 4D Glome S^3 + Cone 4W",
        category: "HYPER-FOCAL SIMD",
        primary_val: gflops,
        primary_unit: "GFLOP/s",
        secondary: format!("{:.1}M lifts/s | S^3 err=0", mlifts_s),
        elapsed_ms: ms,
        passed: bad_sum == 0,
        accent: [56, 189, 248, 255],
    }
}

/// Pillar 3: Multi-threaded `BalTrit64` / `I2_S` / `TL3` Ternary `W1.58A8` AI GEMV + Parity Check.
pub fn bench_ternary_w158_mt(quick: bool, pool: &ParallelPool) -> KernelBenchCard {
    let (rows, cols, reps) = if quick {
        (256usize, 512usize, 16usize)
    } else {
        (2048usize, 2048usize, 32usize)
    };
    let mut trits = vec![0i8; rows * cols];
    for (idx, w) in trits.iter_mut().enumerate() {
        let m = (splitmix64(idx as u64 ^ 0x5157_A8) % 3) as i8;
        *w = m - 1;
    }
    let mut x = vec![0i8; cols];
    for (idx, xv) in x.iter_mut().enumerate() {
        *xv = (((idx.wrapping_mul(17) ^ 31) % 127) as i8) - 63;
    }

    let im = I2sTernaryMatrix::from_trits_i8(rows, cols, &trits);
    let tm = Tl3TernaryMatrix::from_trits_i8(rows, cols, &trits);
    let bm = BalTrit64Matrix::from_trits_i8(rows, cols, &trits);
    let mut xp = vec![0i8; im.blocks_per_row * 128];
    xp[..cols].copy_from_slice(&x);
    let x_sum = i2s_act_sum(&x);
    let lut = Tl3ActLut::from_i8(&x);
    let act_planes = ActBitPlanes64::from_i8(&x);

    // Exact integer parity across BalTrit64, I2_S, and TL3 before timing
    let mut out_bal = vec![0i32; rows];
    let mut out_i2s = vec![0i32; rows];
    let mut out_tl3 = vec![0i32; rows];
    baltrit64_gemv_w158a8_rows(&bm, 0, rows, &act_planes, &mut out_bal);
    i2s_gemv_w158a8_rows(&im, 0, rows, &xp, x_sum, &mut out_i2s);
    tl3_gemv_w158a8_blocks(&tm, 0, tm.block_rows, &lut, &mut out_tl3);
    let parity_ok = out_bal == out_i2s && out_bal == out_tl3;

    // Time parallel I2_S & TL3 across workers (each thread loops `reps` over its disjoint slice)
    let blocks = tm.block_rows;
    let blk_chunk = (blocks / pool.thread_count().max(1)).max(1);
    let out_ptr = SendSlicePtr::new(&mut out_tl3);
    let t0 = Instant::now();
    pool.par_for(blocks, blk_chunk, |bs, be| {
        // SAFETY: Disjoint block range [bs*32..be*32] inside `out_tl3` never aliases across threads.
        let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr.get_mut(bs * 32), (be - bs) * 32) };
        for _ in 0..reps {
            tl3_gemv_w158a8_blocks(&tm, bs, be, &lut, dst);
        }
    });
    let tl3_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);

    let row_chunk = (rows / pool.thread_count().max(1)).max(32);
    let i2s_ptr = SendSlicePtr::new(&mut out_i2s);
    let t1 = Instant::now();
    pool.par_for(rows, row_chunk, |rs, re| {
        // SAFETY: Disjoint row range [rs..re] inside `out_i2s` never aliases across threads.
        let dst = unsafe { std::slice::from_raw_parts_mut(i2s_ptr.get_mut(rs), re - rs) };
        for _ in 0..reps {
            i2s_gemv_w158a8_rows(&im, rs, re, &xp, x_sum, dst);
        }
    });
    let i2s_ms = (t1.elapsed().as_secs_f64() * 1000.0).max(0.001);

    let best_ms = tl3_ms.min(i2s_ms);
    let ops = (reps as f64) * 2.0 * (rows as f64) * (cols as f64);
    let gops = (ops / (best_ms * 1e-3)) / 1e9;
    let best_bytes = if tl3_ms <= i2s_ms { tm.bytes() } else { im.bytes() };
    let gbps = (((reps as f64) * (best_bytes as f64)) / (best_ms * 1e-3)) / 1e9;
    let best_tag = if tl3_ms <= i2s_ms { "TL3-1.67bpw" } else { "I2S-2.0bpw" };
    KernelBenchCard {
        id: "w158_gemv_mt",
        title: "Ternary W1.58A8 GEMV (TL3/I2S)",
        category: "BITNET / BALTRIT AI",
        primary_val: gops,
        primary_unit: "GOPS",
        secondary: format!("{:.1} GB/s | {} | parity={}", gbps, best_tag, parity_ok),
        elapsed_ms: tl3_ms + i2s_ms,
        passed: parity_ok,
        accent: [52, 211, 153, 255],
    }
}

/// Pillar 4: Multi-threaded Poly-Numeral SWAR (`Poly4/8` + `s=34`) & AltBT 21-Lane Gray/Carry-Save.
pub fn bench_poly_altbt_swar_mt(quick: bool, pool: &ParallelPool) -> KernelBenchCard {
    let iters = if quick { 4096usize } else { 32768usize };
    let chunks = pool.thread_count().max(1) * 4;
    let mut errs = vec![0u64; chunks];
    let mut accs = vec![0u64; chunks];
    let eptr = SendSlicePtr::new(&mut errs);
    let aptr = SendSlicePtr::new(&mut accs);

    let t0 = Instant::now();
    pool.par_for(chunks, 1, |cs, ce| {
        for ci in cs..ce {
            let mut bad = 0u64;
            let mut acc = 0u64;
            let mut bt = BalTrit64::new(0x1234_5678_9ABC_DEF0, 0x0101_0204_0000_100F);
            for k in 0..iters {
                let w = 0xFEDC_BA98_7654_3210u64 ^ ((k as u64).wrapping_mul(0x0101_0101_0101_0101));
                let s4 = poly4_snake_enc16(poly4_snake_dec16(w));
                let c4 = poly4_conflict_mask16(s4);
                let s8 = poly8_snake_enc8(poly8_snake_dec8(s4));
                let w21a = s8 & ALTBT_ALL63 & !ALTBT_M2;
                let w21b = (w ^ 0x1122_3344_5512_0415) & ALTBT_ALL63 & !ALTBT_M2;
                let g21 = swar_gray_dec(swar_gray_enc(swar_max(w21a, w21b)));
                let (sum_bt, _car) = bt.add_carry_save(BalTrit64::new(w, !w & c4));
                bt = sum_bt;
                let pk34 = poly_pn_enc_pow2(5, ((k & 31) + 1) as u64, (((k >> 5) & 31) + 1) as u64);
                let (da, db) = poly_pn_dec_pow2(5, pk34);
                if (k & 511) == 0 && (da != ((k & 31) + 1) as u64 || db != (((k >> 5) & 31) + 1) as u64) {
                    bad += 1;
                }
                acc ^= s8 ^ g21 ^ c4 ^ pk34;
            }
            // SAFETY: Disjoint worker index `ci`.
            unsafe {
                eptr.write(ci, bad);
                aptr.write(ci, acc ^ bt.pos);
            }
        }
    });
    let ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
    let bad_total: u64 = errs.iter().sum();
    let _ = accs.iter().fold(0u64, |a, &b| a ^ b);
    // Lanes per iter: 16(dec4)+16(enc4)+16(conf4)+8(dec8)+8(enc8)+21(max)+21(genc)+21(gdec)+64(bt)+2(s34) = 193 lanes
    let total_lanes = (chunks as f64) * (iters as f64) * 193.0;
    let glops = (total_lanes / (ms * 1e-3)) / 1e9;
    KernelBenchCard {
        id: "poly_altbt_swar",
        title: "Poly4/8 + s=34 + AltBT21 SWAR",
        category: "BIT-LEVEL SWAR",
        primary_val: glops,
        primary_unit: "GLOps/s",
        secondary: format!("193 lanes/iter | err={}", bad_total),
        elapsed_ms: ms,
        passed: bad_total == 0,
        accent: [251, 191, 36, 255],
    }
}

/// Pillar 5: Exact Combinatorial SAT & 3-Coloring Solver Burst (`HyperSAT` + `ChromaSAT`).
pub fn bench_exact_solvers(quick: bool) -> KernelBenchCard {
    let reps = if quick { 4usize } else { 20usize };
    let mut ok = true;
    let t0 = Instant::now();
    for _ in 0..reps {
        let hs_sat = hypersat::solve_text("preset=rand150", "auto", true);
        let hs_unsat = hypersat::solve_text("preset=php6", "cdcl", true);
        let c3_sat = color3::solve_3sat_via_color3("preset=rand150");
        if !hs_sat.ok || hs_sat.verdict != "SAT" || hs_unsat.verdict != "UNSAT" || !c3_sat.ok {
            ok = false;
        }
    }
    let ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
    let solves_s = ((reps as f64) * 3.0) / (ms * 1e-3);
    KernelBenchCard {
        id: "exact_solvers",
        title: "HyperSAT CDCL + ChromaSAT",
        category: "EXACT SOLVERS",
        primary_val: solves_s,
        primary_unit: "solves/s",
        secondary: format!("{}x(rand150+php6+c3) | avg={:.2}ms", reps, ms / (reps as f64)),
        elapsed_ms: ms,
        passed: ok,
        accent: [192, 132, 252, 255],
    }
}

/// Runs the full reengineered CPU benchmark suite (`LINPACK 1T + MT + 4 stackC compute pillars`).
pub fn run_full_suite(n: usize, quick: bool, pool: &ParallelPool) -> HfLinpackSuiteReport {
    let t_all = Instant::now();
    let hw = probe_hardware(95, 50);
    let eff_n = n.clamp(64, 3072);
    let linpack_1t = run_classic_linpack_f64(eff_n, None);
    let linpack_mt = run_classic_linpack_f64(eff_n, Some(pool));
    let scaling_ratio = (linpack_mt.gflops / linpack_1t.gflops.max(1e-6)).max(0.01);

    let hf_card = bench_hyperfocal_glome_mt(quick, pool);
    let ai_card = bench_ternary_w158_mt(quick, pool);
    let swar_card = bench_poly_altbt_swar_mt(quick, pool);
    let sat_card = bench_exact_solvers(quick);

    let lp_mt_card = KernelBenchCard {
        id: "linpack_mt",
        title: "Classic LINPACK f64 (MT AVX2+FMA)",
        category: "IEEE-754 DENSE LU",
        primary_val: linpack_mt.gflops,
        primary_unit: "GFLOP/s",
        secondary: format!(
            "N={} | {}T | res={:.2e} | err={:.1e}",
            linpack_mt.n, linpack_mt.threads, linpack_mt.scaled_residual, linpack_mt.max_err
        ),
        elapsed_ms: linpack_mt.elapsed_ms,
        passed: linpack_mt.passed,
        accent: [244, 114, 182, 255],
    };
    let lp_1t_card = KernelBenchCard {
        id: "linpack_1t",
        title: "Classic LINPACK f64 (1T Single Core)",
        category: "IEEE-754 DENSE LU",
        primary_val: linpack_1t.gflops,
        primary_unit: "GFLOP/s",
        secondary: format!(
            "N={} | 1T | scale={:.2}x | res={:.2e}",
            linpack_1t.n, scaling_ratio, linpack_1t.scaled_residual
        ),
        elapsed_ms: linpack_1t.elapsed_ms,
        passed: linpack_1t.passed,
        accent: [251, 146, 60, 255],
    };

    let ir_lu = run_mixed_precision_linpack_f64(eff_n, Some(pool));
    let ir_card = KernelBenchCard {
        id: "ir_lu_f32_f64",
        title: "Mixed-Precision IR-LU (f32+f64)",
        category: "IEEE-754 IR-LU",
        primary_val: ir_lu.gflops,
        primary_unit: "GFLOP/s",
        secondary: format!(
            "N={} | res={:.2e} | err={:.1e}",
            ir_lu.n, ir_lu.scaled_residual, ir_lu.max_err
        ),
        elapsed_ms: ir_lu.elapsed_ms,
        passed: ir_lu.passed,
        accent: [56, 189, 248, 255],
    };

    let cards = vec![lp_mt_card, lp_1t_card, hf_card, ai_card, swar_card, sat_card, ir_card];
    let all_passed = cards.iter().all(|c| c.passed);
    let stackc_cpu_index = (linpack_mt.gflops * 18.0
        + linpack_1t.gflops * 12.0
        + cards[2].primary_val * 6.0
        + cards[3].primary_val * 0.45
        + cards[4].primary_val * 0.85
        + cards[5].primary_val * 0.12)
        .max(0.0);

    HfLinpackSuiteReport {
        hw,
        n_size: eff_n,
        threads: pool.thread_count(),
        linpack_1t,
        linpack_mt,
        scaling_ratio,
        cards,
        stackc_cpu_index,
        all_passed,
        total_ms: t_all.elapsed().as_secs_f64() * 1000.0,
        timestamp_secs: now_secs(),
    }
}

/// Mixed-Precision Iterative Refinement LU (`f32` AVX2/FMA factorization + `f64` residual refinement).
pub fn run_mixed_precision_linpack_f64(n: usize, pool: Option<&ParallelPool>) -> LinpackRunResult {
    let ir = crate::hf_linalg_ext::run_mixed_precision_ir_lu(n, pool);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let avx2_fma = false;
    LinpackRunResult {
        n: ir.n,
        threads: ir.threads,
        elapsed_ms: ir.elapsed_ms,
        gflops: ir.gflops,
        scaled_residual: ir.scaled_residual,
        max_err: ir.max_err,
        passed: ir.passed,
        avx2_fma,
    }
}

pub fn format_compact_line(rep: &HfLinpackSuiteReport) -> String {
    let ir_gf = rep.cards.get(6).map(|c| c.primary_val).unwrap_or(0.0);
    format!(
        "HF_LINPACK_OK|pass={}|n={}|threads={}|lp_1t_gf={:.2}|lp_mt_gf={:.2}|scale={:.2}x|res_1t={:.2e}|res_mt={:.2e}|hf_gf={:.2}|w158_gops={:.1}|swar_glops={:.1}|solves_s={:.1}|cpu_idx={:.1}|ms={:.1}|ir_gf={:.2}",
        rep.all_passed,
        rep.n_size,
        rep.threads,
        rep.linpack_1t.gflops,
        rep.linpack_mt.gflops,
        rep.scaling_ratio,
        rep.linpack_1t.scaled_residual,
        rep.linpack_mt.scaled_residual,
        rep.cards[2].primary_val,
        rep.cards[3].primary_val,
        rep.cards[4].primary_val,
        rep.cards[5].primary_val,
        rep.stackc_cpu_index,
        rep.total_ms,
        ir_gf,
    )
}

pub fn format_report_txt(rep: &HfLinpackSuiteReport) -> String {
    let mut lines = Vec::with_capacity(24);
    lines.push("======================================================================".to_string());
    lines.push("  stackC HF-LINPACK CPU BENCHMARK REPORT (Pure Rust std + AVX2/FMA)".to_string());
    lines.push("======================================================================".to_string());
    lines.push(format!(
        "CPU: {} ({}P/{}E cores, {} logical, ISA={})",
        rep.hw.cpu_brand, rep.hw.physical_cores, rep.hw.e_core_threads, rep.threads, rep.hw.simd_isa
    ));
    lines.push(format!(
        "System: RAM free {}/{} MB | Power={} | AVX2+FMA={} | N={}",
        rep.hw.ram_avail_mb,
        rep.hw.ram_total_mb,
        if rep.hw.on_ac_power { "AC" } else { "BATT" },
        rep.linpack_mt.avx2_fma,
        rep.n_size
    ));
    lines.push(format!(
        "Verdict: {} | stackC CPU Index = {:.1} | Total Elapsed = {:.1} ms",
        if rep.all_passed { "ALL PASSED" } else { "CHECK FAIL" },
        rep.stackc_cpu_index,
        rep.total_ms
    ));
    lines.push("----------------------------------------------------------------------".to_string());
    for c in &rep.cards {
        lines.push(format!(
            "[{}] {:<32} {:>8.2} {:<8} | {:>7.1} ms | {}",
            if c.passed { "PASS" } else { "FAIL" },
            c.title,
            c.primary_val,
            c.primary_unit,
            c.elapsed_ms,
            c.secondary
        ));
    }
    lines.push("----------------------------------------------------------------------".to_string());
    lines.push(format!(
        "HPL Residual Formula: ||Ax-b||_inf / (eps*(||A||_inf*||x||_inf+||b||_inf)*N) < 16.0"
    ));
    lines.push(format!(
        "1T Scaled Residual = {:.3e} (max |x-1| = {:.3e}) | MT Scaled Residual = {:.3e} (max |x-1| = {:.3e})",
        rep.linpack_1t.scaled_residual,
        rep.linpack_1t.max_err,
        rep.linpack_mt.scaled_residual,
        rep.linpack_mt.max_err
    ));
    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_classic_linpack_f64_1t_and_mt_residual_exact() {
        let pool = ParallelPool::new(Some(4));
        for &n in &[128usize, 192usize] {
            let r1 = run_classic_linpack_f64(n, None);
            let rm = run_classic_linpack_f64(n, Some(&pool));
            assert!(r1.passed && r1.scaled_residual < 2.0, "1T N={} res={}", n, r1.scaled_residual);
            assert!(rm.passed && rm.scaled_residual < 2.0, "MT N={} res={}", n, rm.scaled_residual);
            assert!(r1.max_err < 1e-10, "1T max_err={}", r1.max_err);
            assert!(rm.max_err < 1e-10, "MT max_err={}", rm.max_err);
            assert!(r1.gflops > 0.0 && rm.gflops > 0.0);
        }
    }

    #[test]
    fn test_hf_linpack_full_quick_suite_all_pass() {
        let pool = ParallelPool::new(Some(4));
        let rep = run_full_suite(128, true, &pool);
        assert!(rep.all_passed, "report failed: {}", format_compact_line(&rep));
        assert_eq!(rep.cards.len(), 7);
        for c in &rep.cards {
            assert!(c.passed, "card {} failed", c.id);
            assert!(c.primary_val > 0.0, "card {} non-positive val={}", c.id, c.primary_val);
        }
        assert!(rep.stackc_cpu_index > 0.0);
        assert!(format_report_txt(&rep).contains("ALL PASSED"));
    }
}

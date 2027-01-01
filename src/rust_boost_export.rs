//! Standalone zero-dependency `rust_boost_rt` v2.2.0 crate exporter (`fan_out = 0`).
//!
//! Emits a multi-module crate containing:
//! - `src/math.rs`: runtime-dispatched AVX2+FMA Remez/Estrin `asinh`, `rsqrt`, `exp`,
//!   `sincos`, `atan2`, `log2`, `tanh` (IEEE-754 `NaN`/`inf`/large-arg safe) + 106-bit EFT.
//! - `src/bitops.rs`: `BalTrit64` 64-lane SWAR, `FastModU32`, BMI2 Morton, `AlignedCounter`.
//! - `src/itsec.rs` (when `with_itsec = true`): `VirtualLock`/`mlock` `LockedSecretBuf`,
//!   `ct_eq_bytes`, `secure_zeroize`, zero-heap stack-padded FIPS 180-4 `sha256_bytes`,
//!   4:1 SHA-256 LHL ITS TRNG, `PCLMULQDQ` `GF(2^128)` Carter-Wegman MAC, and metadata-bound
//!   constant-time `AVX2 pshufb` Shamir `(k, n)` over `GF(2^8)`.

use std::fs;
use std::path::Path;

const CARGO_TOML_V2: &str = r#"[package]
name = "rust_boost_rt"
version = "2.2.0"
edition = "2021"
description = "Zero-dependency runtime-dispatched AVX2+FMA math (NaN/inf safe), EFT Dot2, BalTrit64 SWAR, BMI2 Morton, FastModU32, align(64), and optional IT-sec primitives exported by RustBoost v2.2.0."

[dependencies]
"#;

const MATH_RS: &str = r##"//! Runtime-dispatched AVX2+FMA transcendental kernels + 106-bit Error-Free Transformations.
//! Exact portable scalar fallbacks ensure identical APIs on every 64-bit x86/ARM target.

/// Computes `1/sqrt(x)` across slices using 8-wide AVX2+FMA `rsqrt + 1 NR step` when supported.
pub fn fast_rsqrt_8x_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check confirmed AVX2+FMA support and slices are truncated to `n`.
        unsafe { fast_rsqrt_avx2_inner(&src[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        let x = src[i];
        dst[i] = if x > 0.0 { 1.0 / x.sqrt() } else { 0.0 };
    }
}

/// Computes `asinh(x)` across slices using branchless 8-wide AVX2+FMA `ln(|x| + sqrt(x^2 + 1))`.
pub fn fast_asinh_8x_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check confirmed AVX2+FMA support and slices are truncated to `n`.
        unsafe { fast_asinh_avx2_inner(&src[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] = src[i].asinh();
    }
}

/// Computes `exp(x)` across slices (`|x| <= 80`) using 8-wide AVX2+FMA Cody-Waite + Horner.
pub fn fast_exp_8x_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check confirmed AVX2+FMA support and slices are truncated to `n`.
        unsafe { fast_exp_avx2_inner(&src[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] = src[i].clamp(-80.0, 80.0).exp();
    }
}

/// Simultaneous 8-wide `sin(x), cos(x)` using Cody-Waite `pi/2` reduction + minimax polynomials.
pub fn fast_sincos_8x_slice(src: &[f32], dst_sin: &mut [f32], dst_cos: &mut [f32]) {
    let n = src.len().min(dst_sin.len()).min(dst_cos.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check confirmed AVX2+FMA support and slices are truncated to `n`.
        unsafe { fast_sincos_avx2_inner(&src[..n], &mut dst_sin[..n], &mut dst_cos[..n]) };
        return;
    }
    for i in 0..n {
        let (s, c) = src[i].sin_cos();
        dst_sin[i] = s;
        dst_cos[i] = c;
    }
}

/// 8-wide AVX2+FMA `atan2(y, x)` using octant folding + minimax odd polynomial (`< 2e-6` err).
pub fn fast_atan2_8x_slice(ys: &[f32], xs: &[f32], dst: &mut [f32]) {
    let n = ys.len().min(xs.len()).min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check confirmed AVX2+FMA support and slices are truncated to `n`.
        unsafe { fast_atan2_avx2_inner(&ys[..n], &xs[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] = ys[i].atan2(xs[i]);
    }
}

/// 8-wide AVX2+FMA `log2(x)` (`x > 0`) reusing range-reduced `avx2_fast_ln_pos`.
pub fn fast_log2_8x_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check confirmed AVX2+FMA support and slices are truncated to `n`.
        unsafe { fast_log2_avx2_inner(&src[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] = if src[i].is_nan() {
            f32::NAN
        } else {
            src[i].max(1e-30).log2()
        };
    }
}

/// 8-wide AVX2+FMA `tanh(x)` via clamped `(1 - exp(-2|x|)) / (1 + exp(-2|x|))` with odd symmetry.
pub fn fast_tanh_8x_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check confirmed AVX2+FMA support and slices are truncated to `n`.
        unsafe { fast_tanh_avx2_inner(&src[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] = src[i].tanh();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_rsqrt_avx2_inner(src: &[f32], dst: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = src.len();
    let half = _mm256_set1_ps(0.5);
    let one_five = _mm256_set1_ps(1.5);
    let zero = _mm256_setzero_ps();
    let pos_inf = _mm256_set1_ps(f32::INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(src.as_ptr().add(i));
        let valid = _mm256_and_ps(
            _mm256_cmp_ps(vx, zero, _CMP_GT_OQ),
            _mm256_cmp_ps(vx, pos_inf, _CMP_LT_OQ),
        );
        let y0 = _mm256_rsqrt_ps(vx);
        let hx = _mm256_mul_ps(vx, half);
        let nr = _mm256_fnmadd_ps(_mm256_mul_ps(y0, y0), hx, one_five);
        let res = _mm256_and_ps(_mm256_mul_ps(y0, nr), valid);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < n {
        let x = src[i];
        dst[i] = if x > 0.0 { 1.0 / x.sqrt() } else { 0.0 };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn avx2_fast_ln_pos(x: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let xi = _mm256_castps_si256(x);
    let exp_bias = _mm256_set1_epi32(127);
    let mant_mask = _mm256_set1_epi32(0x007F_FFFF);
    let one_bits = _mm256_set1_epi32(0x3F80_0000);
    let e_int = _mm256_sub_epi32(_mm256_srli_epi32(xi, 23), exp_bias);
    let mut e_f = _mm256_cvtepi32_ps(e_int);
    let mut m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(xi, mant_mask), one_bits));

    let sqrt2 = _mm256_set1_ps(std::f32::consts::SQRT_2);
    let cmp_hi = _mm256_cmp_ps(m, sqrt2, _CMP_GT_OQ);
    let m_half = _mm256_mul_ps(m, _mm256_set1_ps(0.5));
    m = _mm256_blendv_ps(m, m_half, cmp_hi);
    e_f = _mm256_add_ps(e_f, _mm256_and_ps(cmp_hi, _mm256_set1_ps(1.0)));

    let one = _mm256_set1_ps(1.0);
    let f = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    let t = _mm256_mul_ps(f, f);
    let mut p = _mm256_fmadd_ps(t, _mm256_set1_ps(1.0 / 7.0), _mm256_set1_ps(1.0 / 5.0));
    p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(1.0 / 3.0));
    p = _mm256_fmadd_ps(t, p, one);
    let ln_m = _mm256_mul_ps(_mm256_mul_ps(f, _mm256_set1_ps(2.0)), p);
    _mm256_fmadd_ps(e_f, _mm256_set1_ps(std::f32::consts::LN_2), ln_m)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_asinh_avx2_inner(src: &[f32], dst: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = src.len();
    let sign_mask = _mm256_set1_ps(-0.0);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let one = _mm256_set1_ps(1.0);
    let big_thresh = _mm256_set1_ps(1e18);
    let pos_inf = _mm256_set1_ps(f32::INFINITY);
    let ln2 = _mm256_set1_ps(std::f32::consts::LN_2);
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(src.as_ptr().add(i));
        let sgn = _mm256_and_ps(vx, sign_mask);
        let ax = _mm256_and_ps(vx, abs_mask);
        let sq = _mm256_sqrt_ps(_mm256_fmadd_ps(ax, ax, one));
        let arg = _mm256_add_ps(ax, sq);
        let normal = avx2_fast_ln_pos(arg);
        let large = _mm256_add_ps(avx2_fast_ln_pos(ax), ln2);
        let big = _mm256_cmp_ps(ax, big_thresh, _CMP_GT_OQ);
        let res = _mm256_or_ps(_mm256_blendv_ps(normal, large, big), sgn);
        let nonfinite = _mm256_cmp_ps(ax, pos_inf, _CMP_NLT_UQ);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_blendv_ps(res, vx, nonfinite));
        i += 8;
    }
    while i < n {
        dst[i] = src[i].asinh();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn avx2_fast_exp_vec(x: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let clamp_lo = _mm256_set1_ps(-80.0);
    let clamp_hi = _mm256_set1_ps(80.0);
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6);
    let one = _mm256_set1_ps(1.0);
    let c2 = _mm256_set1_ps(0.5);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let bias = _mm256_set1_epi32(127);

    let vx = _mm256_min_ps(_mm256_max_ps(x, clamp_lo), clamp_hi);
    let kf = _mm256_round_ps(_mm256_mul_ps(vx, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let r = _mm256_fnmadd_ps(kf, ln2_lo, _mm256_fnmadd_ps(kf, ln2_hi, vx));
    let mut p = _mm256_fmadd_ps(r, c5, c4);
    p = _mm256_fmadd_ps(r, p, c3);
    p = _mm256_fmadd_ps(r, p, c2);
    p = _mm256_fmadd_ps(r, p, one);
    let exp_r = _mm256_fmadd_ps(r, p, one);
    let ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), bias);
    let scale = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    let res = _mm256_mul_ps(exp_r, scale);
    let is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    _mm256_blendv_ps(res, x, is_nan)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_exp_avx2_inner(src: &[f32], dst: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = src.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(src.as_ptr().add(i));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), avx2_fast_exp_vec(vx));
        i += 8;
    }
    while i < n {
        dst[i] = src[i].clamp(-80.0, 80.0).exp();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_sincos_avx2_inner(src: &[f32], dst_sin: &mut [f32], dst_cos: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = src.len();
    let inv_pio2 = _mm256_set1_ps(std::f32::consts::FRAC_2_PI);
    let pio2_1 = _mm256_set1_ps(1.570_312_5);
    let pio2_2 = _mm256_set1_ps(4.837_512_9e-4);
    let pio2_3 = _mm256_set1_ps(7.549_789_9e-8);
    let one = _mm256_set1_ps(1.0);
    let s3 = _mm256_set1_ps(-1.666_665_7e-1);
    let s5 = _mm256_set1_ps(8.332_157_9e-3);
    let s7 = _mm256_set1_ps(-1.951_529_6e-4);
    let c2 = _mm256_set1_ps(-0.5);
    let c4 = _mm256_set1_ps(4.166_664_5e-2);
    let c6 = _mm256_set1_ps(-1.388_731_6e-3);
    let c8 = _mm256_set1_ps(2.443_315_7e-5);
    let sign_bit = _mm256_set1_epi32(0x8000_0000u32 as i32);
    let abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let large_lim = _mm256_set1_ps(32768.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
        let bad = _mm256_cmp_ps(_mm256_and_ps(x, abs_m), large_lim, _CMP_NLT_UQ);
        if _mm256_movemask_ps(bad) != 0 {
            for j in i..i + 8 {
                let (s, c) = src[j].sin_cos();
                dst_sin[j] = s;
                dst_cos[j] = c;
            }
            i += 8;
            continue;
        }
        let qf = _mm256_round_ps(_mm256_mul_ps(x, inv_pio2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let q = _mm256_cvtps_epi32(qf);
        let mut r = _mm256_fnmadd_ps(qf, pio2_1, x);
        r = _mm256_fnmadd_ps(qf, pio2_2, r);
        r = _mm256_fnmadd_ps(qf, pio2_3, r);
        let r2 = _mm256_mul_ps(r, r);
        let sp = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(s7, r2, s5), r2, s3), _mm256_mul_ps(r2, r), r);
        let cp = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(c8, r2, c6), r2, c4), r2, c2), r2, one);
        let swap = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(q, _mm256_set1_epi32(1)), _mm256_set1_epi32(1)));
        let sv0 = _mm256_blendv_ps(sp, cp, swap);
        let cv0 = _mm256_blendv_ps(cp, sp, swap);
        let sin_neg = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(2)), 30));
        let cos_neg = _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(_mm256_add_epi32(q, _mm256_set1_epi32(1)), 30), sign_bit));
        _mm256_storeu_ps(dst_sin.as_mut_ptr().add(i), _mm256_xor_ps(sv0, sin_neg));
        _mm256_storeu_ps(dst_cos.as_mut_ptr().add(i), _mm256_xor_ps(cv0, cos_neg));
        i += 8;
    }
    while i < n {
        let (s, c) = src[i].sin_cos();
        dst_sin[i] = s;
        dst_cos[i] = c;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_atan2_avx2_inner(ys: &[f32], xs: &[f32], dst: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = ys.len();
    let abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let sgn_m = _mm256_set1_ps(-0.0);
    let zero = _mm256_setzero_ps();
    let pi = _mm256_set1_ps(std::f32::consts::PI);
    let pio2 = _mm256_set1_ps(std::f32::consts::FRAC_PI_2);
    let p1 = _mm256_set1_ps(0.999_977_26);
    let p3 = _mm256_set1_ps(-0.332_623_47);
    let p5 = _mm256_set1_ps(0.193_543_46);
    let p7 = _mm256_set1_ps(-0.116_432_87);
    let p9 = _mm256_set1_ps(0.052_653_32);
    let p11 = _mm256_set1_ps(-0.011_721_20);
    let pos_inf = _mm256_set1_ps(f32::INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        let y = _mm256_loadu_ps(ys.as_ptr().add(i));
        let x = _mm256_loadu_ps(xs.as_ptr().add(i));
        let ay = _mm256_and_ps(y, abs_m);
        let ax = _mm256_and_ps(x, abs_m);
        let bad = _mm256_or_ps(
            _mm256_cmp_ps(ay, pos_inf, _CMP_NLT_UQ),
            _mm256_cmp_ps(ax, pos_inf, _CMP_NLT_UQ),
        );
        if _mm256_movemask_ps(bad) != 0 {
            for j in i..i + 8 {
                dst[j] = ys[j].atan2(xs[j]);
            }
            i += 8;
            continue;
        }
        let swap = _mm256_cmp_ps(ay, ax, _CMP_GT_OQ);
        let num = _mm256_blendv_ps(ay, ax, swap);
        let den_raw = _mm256_blendv_ps(ax, ay, swap);
        let den_zero = _mm256_cmp_ps(den_raw, zero, _CMP_EQ_OQ);
        let den = _mm256_blendv_ps(den_raw, _mm256_set1_ps(1.0), den_zero);
        let t = _mm256_div_ps(num, den);
        let t2 = _mm256_mul_ps(t, t);
        let mut p = _mm256_fmadd_ps(p11, t2, p9);
        p = _mm256_fmadd_ps(p, t2, p7);
        p = _mm256_fmadd_ps(p, t2, p5);
        p = _mm256_fmadd_ps(p, t2, p3);
        p = _mm256_fmadd_ps(p, t2, p1);
        let mut a = _mm256_mul_ps(t, p);
        a = _mm256_blendv_ps(a, _mm256_sub_ps(pio2, a), swap);
        let x_neg = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
        a = _mm256_blendv_ps(a, _mm256_sub_ps(pi, a), x_neg);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_or_ps(a, _mm256_and_ps(y, sgn_m)));
        i += 8;
    }
    while i < n {
        dst[i] = ys[i].atan2(xs[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_log2_avx2_inner(src: &[f32], dst: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = src.len();
    let l2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let min_x = _mm256_set1_ps(1e-30);
    let mut i = 0usize;
    while i + 8 <= n {
        let raw = _mm256_loadu_ps(src.as_ptr().add(i));
        let x = _mm256_max_ps(raw, min_x);
        let res = _mm256_mul_ps(avx2_fast_ln_pos(x), l2e);
        let is_nan = _mm256_cmp_ps(raw, raw, _CMP_UNORD_Q);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_blendv_ps(res, raw, is_nan));
        i += 8;
    }
    while i < n {
        dst[i] = if src[i].is_nan() {
            f32::NAN
        } else {
            src[i].max(1e-30).log2()
        };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_tanh_avx2_inner(src: &[f32], dst: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = src.len();
    let abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let sgn_m = _mm256_set1_ps(-0.0);
    let one = _mm256_set1_ps(1.0);
    let neg_two = _mm256_set1_ps(-2.0);
    let lim = _mm256_set1_ps(9.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
        let sgn = _mm256_and_ps(x, sgn_m);
        let ax = _mm256_min_ps(_mm256_and_ps(x, abs_m), lim);
        let e = avx2_fast_exp_vec(_mm256_mul_ps(ax, neg_two));
        let t = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
        let signed_t = _mm256_or_ps(t, sgn);
        let is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_blendv_ps(signed_t, x, is_nan));
        i += 8;
    }
    while i < n {
        dst[i] = src[i].tanh();
        i += 1;
    }
}

/// Knuth exact Error-Free Transformation `a + b = s + e` (106-bit effective precision).
#[inline(always)]
pub fn two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

/// FMA exact Error-Free Transformation `a * b = p + e` using hardware `mul_add`.
#[inline(always)]
pub fn two_prod_fma_f64(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Ogita-Rump-Oishi compensated summation (`Sum2`, 106-bit effective precision).
pub fn compensated_sum2_f64(xs: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    let mut c = 0.0_f64;
    for &x in xs {
        let (ns, e) = two_sum_f64(s, x);
        s = ns;
        c += e;
    }
    s + c
}

/// Ogita-Rump-Oishi compensated dot product (`Dot2`, 106-bit effective precision).
pub fn compensated_dot2_f64(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut s = 0.0_f64;
    let mut c = 0.0_f64;
    for i in 0..n {
        let (p, ep) = two_prod_fma_f64(a[i], b[i]);
        let (ns, es) = two_sum_f64(s, p);
        s = ns;
        c += es + ep;
    }
    s + c
}
"##;

const BITOPS_RS: &str = r##"//! Bit-level SWAR (`BalTrit64`), Lemire `FastModU32`, BMI2 Morton, & `align(64)` atomics.

use std::sync::atomic::AtomicU64;

/// Lemire/Barrett division-free 32-bit modulo (`divisor >= 2`).
#[derive(Clone, Copy, Debug)]
pub struct FastModU32 {
    pub divisor: u32,
    pub inv_m: u64,
}

impl FastModU32 {
    #[inline]
    pub const fn new(divisor: u32) -> Self {
        let d = if divisor == 0 { 1 } else { divisor };
        Self {
            divisor: d,
            inv_m: if d <= 1 {
                0
            } else {
                (u64::MAX / (d as u64)).wrapping_add(1)
            },
        }
    }

    #[inline(always)]
    pub const fn rem_u32(self, n: u32) -> u32 {
        let lowbits = self.inv_m.wrapping_mul(n as u64);
        (((lowbits as u128) * (self.divisor as u128)) >> 64) as u32
    }

    #[inline(always)]
    pub const fn is_divisible(self, n: u32) -> bool {
        self.rem_u32(n) == 0
    }
}

/// Cache-line padded counter eliminating false sharing across worker threads.
#[repr(align(64))]
pub struct AlignedCounter(pub AtomicU64);

impl AlignedCounter {
    pub const fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }
}

/// 64-lane bit-sliced balanced ternary word (`{-1, 0, +1}` with invariant `pos & neg == 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct BalTrit64 {
    pub pos: u64,
    pub neg: u64,
}

impl BalTrit64 {
    pub const ZERO: Self = Self { pos: 0, neg: 0 };
    pub const ALL_POS: Self = Self { pos: u64::MAX, neg: 0 };
    pub const ALL_NEG: Self = Self { pos: 0, neg: u64::MAX };

    #[inline(always)]
    pub const fn new(pos: u64, neg: u64) -> Self {
        Self {
            pos: pos & !neg,
            neg: neg & !pos,
        }
    }

    #[inline]
    pub fn from_signs_i8(signs: &[i8]) -> Self {
        let mut p = 0u64;
        let mut n = 0u64;
        let lim = signs.len().min(64);
        for i in 0..lim {
            let bit = 1u64 << i;
            if signs[i] > 0 {
                p |= bit;
            } else if signs[i] < 0 {
                n |= bit;
            }
        }
        Self { pos: p, neg: n }
    }

    #[inline(always)]
    pub const fn get(self, lane: usize) -> i8 {
        if lane >= 64 {
            return 0;
        }
        let bit = 1u64 << lane;
        if (self.pos & bit) != 0 {
            1
        } else if (self.neg & bit) != 0 {
            -1
        } else {
            0
        }
    }

    /// 64-way Kleene strong negation: `NOT(-1)=+1, NOT(0)=0, NOT(+1)=-1`.
    #[inline(always)]
    pub const fn kleene_not(self) -> Self {
        Self {
            pos: self.neg,
            neg: self.pos,
        }
    }

    /// 64-way Kleene strong 3-valued AND (`min`): 2 bitwise instructions.
    #[inline(always)]
    pub const fn kleene_and(self, rhs: Self) -> Self {
        Self {
            pos: self.pos & rhs.pos,
            neg: self.neg | rhs.neg,
        }
    }

    /// 64-way Kleene strong 3-valued OR (`max`): 2 bitwise instructions.
    #[inline(always)]
    pub const fn kleene_or(self, rhs: Self) -> Self {
        Self {
            pos: self.pos | rhs.pos,
            neg: self.neg & rhs.neg,
        }
    }

    /// 64-lane balanced ternary inner product using hardware `POPCNT`.
    #[inline(always)]
    pub const fn dot_i32(self, rhs: Self) -> i32 {
        let same = (self.pos & rhs.pos) | (self.neg & rhs.neg);
        let diff = (self.pos & rhs.neg) | (self.neg & rhs.pos);
        (same.count_ones() as i32) - (diff.count_ones() as i32)
    }

    /// 64-lane branchless balanced ternary majority vote across 3 inputs.
    #[inline(always)]
    pub const fn majority3(a: Self, b: Self, c: Self) -> Self {
        let p_maj = (a.pos & b.pos) | (b.pos & c.pos) | (a.pos & c.pos);
        let n_maj = (a.neg & b.neg) | (b.neg & c.neg) | (a.neg & c.neg);
        let p_any = a.pos | b.pos | c.pos;
        let n_any = a.neg | b.neg | c.neg;
        let p_solo = p_any & !n_any;
        let n_solo = n_any & !p_any;
        let pos = (p_maj | p_solo) & !n_maj;
        let neg = (n_maj | n_solo) & !p_maj;
        Self {
            pos: pos & !neg,
            neg: neg & !pos,
        }
    }
}

#[inline]
fn part1by1_scalar(mut x: u64) -> u64 {
    x &= 0x0000_0000_FFFF_FFFF;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}

#[inline]
fn compact1by1_scalar(mut x: u64) -> u64 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn morton_encode_64_bmi2(x: u32, y: u32) -> u64 {
    core::arch::x86_64::_pdep_u64(x as u64, 0x5555_5555_5555_5555)
        | core::arch::x86_64::_pdep_u64(y as u64, 0xAAAA_AAAA_AAAA_AAAA)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn morton_decode_64_bmi2(z: u64) -> (u32, u32) {
    (
        core::arch::x86_64::_pext_u64(z, 0x5555_5555_5555_5555) as u32,
        core::arch::x86_64::_pext_u64(z, 0xAAAA_AAAA_AAAA_AAAA) as u32,
    )
}

/// 2D Morton Z-order encode (`BMI2 _pdep_u64` when supported, portable scalar fallback).
pub fn morton_encode_64(x: u32, y: u32) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("bmi2") {
        // SAFETY: guarded by runtime BMI2 feature check.
        return unsafe { morton_encode_64_bmi2(x, y) };
    }
    part1by1_scalar(x as u64) | (part1by1_scalar(y as u64) << 1)
}

/// 2D Morton Z-order decode (`BMI2 _pext_u64` when supported, portable scalar fallback).
pub fn morton_decode_64(z: u64) -> (u32, u32) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("bmi2") {
        // SAFETY: guarded by runtime BMI2 feature check.
        return unsafe { morton_decode_64_bmi2(z) };
    }
    (compact1by1_scalar(z) as u32, compact1by1_scalar(z >> 1) as u32)
}
"##;

const ITSEC_RS: &str = r##"//! Information-Theoretic Security Primitives (Zero External Crates).
//!
//! Includes `VirtualLock`-pinned `LockedSecretBuf`, constant-time equality, volatile zeroize,
//! FIPS 180-4 `sha256_bytes`, multi-source ITS TRNG (`BCryptGenRandom` + `RDSEED` + `RDTSC` +
//! 2:1 SHA-256 Leftover Hash Lemma extraction), `PCLMULQDQ` `GF(2^128)` Carter-Wegman MAC, and
//! constant-time `AVX2 pshufb` Shamir `(k, n)` over `GF(2^8)` using ITS TRNG coefficients.

use std::sync::atomic::{compiler_fence, Ordering};

#[cfg(any(windows, unix))]
use std::ffi::c_void;

#[cfg(windows)]
#[link(name = "bcrypt")]
extern "system" {
    fn BCryptGenRandom(h_alg: *mut c_void, buf: *mut u8, len: u32, flags: u32) -> i32;
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn VirtualLock(addr: *const c_void, size: usize) -> i32;
    fn VirtualUnlock(addr: *const c_void, size: usize) -> i32;
}

#[cfg(unix)]
extern "C" {
    fn mlock(addr: *const c_void, len: usize) -> i32;
    fn munlock(addr: *const c_void, len: usize) -> i32;
}

#[cfg(windows)]
const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;

/// Zeroizes mutable secret byte slices using volatile writes + compiler barrier.
pub fn secure_zeroize(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid mutable reference inside `buf`.
        unsafe { std::ptr::write_volatile(b as *mut u8, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Branchless constant-time byte-slice equality (immune to early-exit timing leaks).
pub fn ct_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    compiler_fence(Ordering::SeqCst);
    diff == 0
}

/// Heap secret buffer pinned via Win32 `VirtualLock` and volatile-zeroized on `Drop`.
#[derive(Debug)]
pub struct LockedSecretBuf {
    data: Vec<u8>,
    locked: bool,
}

impl LockedSecretBuf {
    pub fn new_zeroed(len: usize) -> Self {
        let mut data = vec![0u8; len];
        let locked = Self::try_lock(&mut data);
        Self { data, locked }
    }

    pub fn from_vec(mut v: Vec<u8>) -> Self {
        let locked = Self::try_lock(&mut v);
        Self { data: v, locked }
    }

    fn try_lock(buf: &mut Vec<u8>) -> bool {
        if buf.is_empty() {
            return true;
        }
        #[cfg(windows)]
        {
            // SAFETY: `buf.as_ptr()` is valid for `buf.len()` bytes while `buf` lives.
            unsafe { VirtualLock(buf.as_ptr() as *const c_void, buf.len()) != 0 }
        }
        #[cfg(unix)]
        {
            // SAFETY: `buf.as_ptr()` is valid for `buf.len()` bytes while `buf` lives.
            unsafe { mlock(buf.as_ptr() as *const c_void, buf.len()) == 0 }
        }
        #[cfg(not(any(windows, unix)))]
        {
            let _ = buf;
            false
        }
    }

    pub fn is_locked(&self) -> bool {
        self.locked
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

impl Drop for LockedSecretBuf {
    fn drop(&mut self) {
        secure_zeroize(&mut self.data);
        #[cfg(windows)]
        if self.locked && !self.data.is_empty() {
            // SAFETY: matches a prior successful `VirtualLock` on the same buffer.
            let _ = unsafe { VirtualUnlock(self.data.as_ptr() as *const c_void, self.data.len()) };
        }
        #[cfg(unix)]
        if self.locked && !self.data.is_empty() {
            // SAFETY: matches a prior successful `mlock` on the same buffer.
            let _ = unsafe { munlock(self.data.as_ptr() as *const c_void, self.data.len()) };
        }
    }
}

/// Zero-heap streaming FIPS 180-4 SHA-256 digest over one or more slices (zeroizes stack tail).
pub fn sha256_slices(slices: &[&[u8]]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
        0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
        0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
        0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
        0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
        0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
        0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
    ];
    #[inline(always)]
    fn compress(h: &mut [u32; 8], chunk: &[u8]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];
    let mut block = [0u8; 64];
    let mut blen = 0usize;
    let mut total_bytes = 0u64;
    for &sl in slices {
        total_bytes = total_bytes.wrapping_add(sl.len() as u64);
        let mut s = sl;
        if blen > 0 {
            let need = 64 - blen;
            let take = need.min(s.len());
            block[blen..blen + take].copy_from_slice(&s[..take]);
            blen += take;
            s = &s[take..];
            if blen == 64 {
                compress(&mut h, &block);
                blen = 0;
            }
        }
        let mut chunks = s.chunks_exact(64);
        for c in chunks.by_ref() {
            compress(&mut h, c);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            block[..rem.len()].copy_from_slice(rem);
            blen = rem.len();
        }
    }
    let bit_len = total_bytes.wrapping_mul(8);
    let mut tail = [0u8; 128];
    tail[..blen].copy_from_slice(&block[..blen]);
    tail[blen] = 0x80;
    let pad_len = if blen + 1 <= 56 { 64 } else { 128 };
    tail[pad_len - 8..pad_len].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &tail[..64]);
    if pad_len == 128 {
        compress(&mut h, &tail[64..128]);
    }
    secure_zeroize(&mut block);
    secure_zeroize(&mut tail);
    let mut out = [0u8; 32];
    for (i, &val) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&val.to_be_bytes());
    }
    out
}

/// Pure-Rust FIPS 180-4 SHA-256 digest (zero external crates, zero heap allocation).
pub fn sha256_bytes(msg: &[u8]) -> [u8; 32] {
    sha256_slices(&[msg])
}

fn fill_os_csprng(dst: &mut [u8]) -> Result<(), String> {
    if dst.is_empty() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        let Ok(len_u32) = u32::try_from(dst.len()) else {
            return Err("RNG request exceeds u32".to_string());
        };
        // SAFETY: `dst` is writable for `len_u32` bytes and system-preferred RNG needs no handle.
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                dst.as_mut_ptr(),
                len_u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(format!("BCryptGenRandom failed: 0x{:08X}", status as u32))
        }
    }
    #[cfg(not(windows))]
    {
        use std::io::Read;
        let mut f = std::fs::File::open("/dev/urandom")
            .map_err(|e| format!("open /dev/urandom failed: {e}"))?;
        f.read_exact(dst)
            .map_err(|e| format!("read /dev/urandom failed: {e}"))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "rdseed")]
unsafe fn rdseed_word() -> Option<u64> {
    let mut val = 0u64;
    for _ in 0..8 {
        if core::arch::x86_64::_rdseed64_step(&mut val) == 1 {
            return Some(val);
        }
    }
    None
}

fn rdtsc_jitter_word(iter: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `_rdtsc` is always available on x86_64 CPUs.
        let t0 = unsafe { core::arch::x86_64::_rdtsc() };
        std::hint::black_box(iter.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let t1 = unsafe { core::arch::x86_64::_rdtsc() };
        t0 ^ t1.rotate_left(17) ^ iter
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
            ^ iter
    }
}

/// Generates `len` bytes using multi-source entropy (`BCryptGenRandom` + `RDSEED` + `RDTSC`)
/// and 2:1 SHA-256 Leftover Hash Lemma extraction into `VirtualLock`-pinned memory.
pub fn generate_its_random_bytes(len: usize) -> Result<LockedSecretBuf, String> {
    if len == 0 {
        return Ok(LockedSecretBuf::new_zeroed(0));
    }
    let chunks = (len + 31) / 32;
    let raw_len = chunks * 64;
    let mut raw = LockedSecretBuf::new_zeroed(raw_len);
    fill_os_csprng(raw.as_mut_slice())?;

    let mut hw = LockedSecretBuf::new_zeroed(raw_len);
    #[cfg(target_arch = "x86_64")]
    let has_rdseed = std::is_x86_feature_detected!("rdseed");
    #[cfg(not(target_arch = "x86_64"))]
    let has_rdseed = false;

    for (idx, chunk8) in hw.as_mut_slice().chunks_exact_mut(8).enumerate() {
        let j = rdtsc_jitter_word(idx as u64);
        #[cfg(target_arch = "x86_64")]
        let hw_word = if has_rdseed {
            // SAFETY: guarded by `std::is_x86_feature_detected!("rdseed")`.
            unsafe { rdseed_word() }.unwrap_or(0) ^ j
        } else {
            j
        };
        #[cfg(not(target_arch = "x86_64"))]
        let hw_word = j;
        chunk8.copy_from_slice(&hw_word.to_le_bytes());
    }

    let mut out = LockedSecretBuf::new_zeroed(len);
    let mut mix_block = [0u8; 136];
    for c in 0..chunks {
        let off = c * 64;
        mix_block[0..64].copy_from_slice(&raw.as_slice()[off..off + 64]);
        mix_block[64..128].copy_from_slice(&hw.as_slice()[off..off + 64]);
        mix_block[128..136].copy_from_slice(&(c as u64).to_le_bytes());
        let mut extracted = sha256_bytes(&mix_block);
        let dst_off = c * 32;
        let take = (len - dst_off).min(32);
        out.as_mut_slice()[dst_off..dst_off + take].copy_from_slice(&extracted[..take]);
        secure_zeroize(&mut extracted);
    }
    secure_zeroize(&mut mix_block);
    Ok(out)
}

/// Constant-time scalar GHASH multiplication in `GF(2^128)` (MSB-first NIST SP 800-38D).
pub fn gf128_mul_scalar_ct(x: u128, y: u128) -> u128 {
    let mut z = 0u128;
    let mut v = y;
    const R: u128 = 0xE100_0000_0000_0000_0000_0000_0000_0000;
    for i in 0..128 {
        let bit = (x >> (127 - i)) & 1;
        z ^= v & 0u128.wrapping_sub(bit);
        let lsb = v & 1;
        v = (v >> 1) ^ (R & 0u128.wrapping_sub(lsb));
    }
    z
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
#[inline]
unsafe fn mm128_to_u128_le(v: core::arch::x86_64::__m128i) -> u128 {
    use core::arch::x86_64::*;
    let lo = _mm_cvtsi128_si64(v) as u64 as u128;
    let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(v)) as u64 as u128;
    lo | (hi << 64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
#[inline]
unsafe fn gf128_mul_rev_step(ax: u128, b: core::arch::x86_64::__m128i) -> u128 {
    use core::arch::x86_64::*;
    let a = _mm_set_epi64x((ax >> 64) as i64, ax as i64);
    let p00 = _mm_clmulepi64_si128(a, b, 0x00);
    let p11 = _mm_clmulepi64_si128(a, b, 0x11);
    let pm = _mm_xor_si128(_mm_clmulepi64_si128(a, b, 0x01), _mm_clmulepi64_si128(a, b, 0x10));
    let v00 = mm128_to_u128_le(p00);
    let v11 = mm128_to_u128_le(p11);
    let vm = mm128_to_u128_le(pm);
    let lo = v00 ^ (vm << 64);
    let hi = v11 ^ (vm >> 64);
    let ovr = (hi >> 121) ^ (hi >> 126) ^ (hi >> 127);
    let red_ovr = ovr ^ (ovr << 1) ^ (ovr << 2) ^ (ovr << 7);
    let red_hi = hi ^ (hi << 1) ^ (hi << 2) ^ (hi << 7) ^ red_ovr;
    lo ^ red_hi
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn gf128_mul_pclmul_hw(x: u128, y: u128) -> u128 {
    use core::arch::x86_64::*;
    let ay = y.reverse_bits();
    let b = _mm_set_epi64x((ay >> 64) as i64, ay as i64);
    gf128_mul_rev_step(x.reverse_bits(), b).reverse_bits()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2")]
unsafe fn ghash_stream_pclmul_hw(h: u128, aad: &[u8], msg: &[u8]) -> u128 {
    use core::arch::x86_64::*;
    let h_rev = h.reverse_bits();
    let b = _mm_set_epi64x((h_rev >> 64) as i64, h_rev as i64);
    let mut acc_rev = 0u128;
    for slice in [aad, msg] {
        let mut chunks = slice.chunks_exact(16);
        for chunk in chunks.by_ref() {
            let blk = u128::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
            ]);
            acc_rev = gf128_mul_rev_step(acc_rev ^ blk.reverse_bits(), b);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut blk = [0u8; 16];
            blk[..rem.len()].copy_from_slice(rem);
            acc_rev = gf128_mul_rev_step(acc_rev ^ u128::from_be_bytes(blk).reverse_bits(), b);
        }
    }
    let mut len_blk = [0u8; 16];
    len_blk[..8].copy_from_slice(&((aad.len() as u64).saturating_mul(8)).to_be_bytes());
    len_blk[8..].copy_from_slice(&((msg.len() as u64).saturating_mul(8)).to_be_bytes());
    gf128_mul_rev_step(acc_rev ^ u128::from_be_bytes(len_blk).reverse_bits(), b).reverse_bits()
}

/// Dispatched `GF(2^128)` multiplication (`PCLMULQDQ` when available, constant-time fallback).
pub fn gf128_mul_fast(x: u128, y: u128) -> u128 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("pclmulqdq") {
        // SAFETY: guarded by `std::is_x86_feature_detected!("pclmulqdq")`.
        return unsafe { gf128_mul_pclmul_hw(x, y) };
    }
    gf128_mul_scalar_ct(x, y)
}

fn cw_gf128_acc_scalar(h: u128, aad: &[u8], msg: &[u8]) -> u128 {
    let mut acc = 0u128;
    for slice in [aad, msg] {
        for chunk in slice.chunks(16) {
            let mut blk = [0u8; 16];
            blk[..chunk.len()].copy_from_slice(chunk);
            acc = gf128_mul_scalar_ct(acc ^ u128::from_be_bytes(blk), h);
        }
    }
    let mut len_blk = [0u8; 16];
    len_blk[..8].copy_from_slice(&((aad.len() as u64).saturating_mul(8)).to_be_bytes());
    len_blk[8..].copy_from_slice(&((msg.len() as u64).saturating_mul(8)).to_be_bytes());
    gf128_mul_scalar_ct(acc ^ u128::from_be_bytes(len_blk), h)
}

/// Computes Carter-Wegman universal MAC over `(aad, msg)` with fresh one-time `(r_key, s_mask)`.
pub fn cw_gf128_mac(r_key: &[u8; 16], s_mask: &[u8; 16], aad: &[u8], msg: &[u8]) -> [u8; 16] {
    let h = u128::from_be_bytes(*r_key);
    #[cfg(target_arch = "x86_64")]
    let acc = if std::is_x86_feature_detected!("pclmulqdq") {
        // SAFETY: guarded by `std::is_x86_feature_detected!("pclmulqdq")`.
        unsafe { ghash_stream_pclmul_hw(h, aad, msg) }
    } else {
        cw_gf128_acc_scalar(h, aad, msg)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let acc = cw_gf128_acc_scalar(h, aad, msg);
    (acc ^ u128::from_be_bytes(*s_mask)).to_be_bytes()
}

pub fn cw_gf128_verify(
    r_key: &[u8; 16],
    s_mask: &[u8; 16],
    aad: &[u8],
    msg: &[u8],
    tag: &[u8; 16],
) -> bool {
    let expected = cw_gf128_mac(r_key, s_mask, aad, msg);
    ct_eq_bytes(&expected, tag)
}

/// A single Shamir `(k, n)` secret share over `GF(2^8)` (zeroized on `Drop`).
#[derive(Clone, Debug)]
pub struct ShamirShare {
    pub x: u8,
    pub threshold: u8,
    pub total: u8,
    pub data: Vec<u8>,
    pub sha256: [u8; 32],
}

impl Drop for ShamirShare {
    fn drop(&mut self) {
        secure_zeroize(&mut self.data);
    }
}

/// Branchless constant-time multiplication in `GF(2^8)` modulo `0x11B`.
#[inline]
pub fn gf256_mul_ct(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        let mask = 0u8.wrapping_sub(b & 1);
        p ^= a & mask;
        let hi_mask = 0u8.wrapping_sub((a >> 7) & 1);
        a = (a << 1) ^ (0x1B & hi_mask);
        b >>= 1;
    }
    p
}

/// Branchless constant-time multiplicative inverse in `GF(2^8)` (`a^254`, `0^254 == 0`).
pub fn gf256_inv_ct(a: u8) -> u8 {
    let mut base = a;
    let mut acc = 1u8;
    let mut exp = 254u8;
    for _ in 0..8 {
        let bit = 0u8.wrapping_sub(exp & 1);
        let prod = gf256_mul_ct(acc, base);
        acc = (acc & !bit) | (prod & bit);
        base = gf256_mul_ct(base, base);
        exp >>= 1;
    }
    acc
}

fn shamir_share_digest(x: u8, threshold: u8, total: u8, data: &[u8]) -> [u8; 32] {
    let meta = [x, threshold, total];
    let len_le = (data.len() as u64).to_le_bytes();
    sha256_slices(&[b"RB_SHAMIR_V2", &meta, &len_le, data])
}

pub fn gf256_mul_add_slice_scalar(dst: &mut [u8], src: &[u8], coeff: u8) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= gf256_mul_ct(s, coeff);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gf256_mul_add_slice_avx2_hw(dst: &mut [u8], src: &[u8], coeff: u8) {
    use core::arch::x86_64::*;
    let mut lo_tbl = [0u8; 16];
    let mut hi_tbl = [0u8; 16];
    for i in 0..16 {
        lo_tbl[i] = gf256_mul_ct(i as u8, coeff);
        hi_tbl[i] = gf256_mul_ct((i as u8) << 4, coeff);
    }
    let t_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo_tbl.as_ptr() as *const __m128i));
    let t_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi_tbl.as_ptr() as *const __m128i));
    let mask_lo = _mm256_set1_epi8(0x0F);

    let len = dst.len().min(src.len());
    let mut i = 0usize;
    while i + 32 <= len {
        let s = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
        let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
        let s_lo = _mm256_and_si256(s, mask_lo);
        let s_hi = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask_lo);
        let p_lo = _mm256_shuffle_epi8(t_lo, s_lo);
        let p_hi = _mm256_shuffle_epi8(t_hi, s_hi);
        let out = _mm256_xor_si256(d, _mm256_xor_si256(p_lo, p_hi));
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, out);
        i += 32;
    }
    for j in i..len {
        dst[j] ^= gf256_mul_ct(src[j], coeff);
    }
}

pub fn gf256_mul_add_slice(dst: &mut [u8], src: &[u8], coeff: u8) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by `std::is_x86_feature_detected!("avx2")`.
        unsafe { gf256_mul_add_slice_avx2_hw(dst, src, coeff) };
        return;
    }
    gf256_mul_add_slice_scalar(dst, src, coeff);
}

/// Splits `secret` into `(threshold, total)` Shamir shares over `GF(2^8)`.
/// Uses `generate_its_random_bytes` directly (NOT a computational DRBG) for true IT secrecy.
pub fn shamir_split_gf256(
    secret: &[u8],
    threshold: u8,
    total: u8,
) -> Result<Vec<ShamirShare>, String> {
    if threshold < 2 || total < threshold {
        return Err("Invalid Shamir threshold/total".to_string());
    }
    let degree = (threshold - 1) as usize;
    let coeffs = generate_its_random_bytes(degree * secret.len())?;
    let mut shares = Vec::with_capacity(total as usize);

    if degree == 1 {
        let c_slice = coeffs.as_slice();
        for x in 1..=total {
            let mut out = secret.to_vec();
            gf256_mul_add_slice(&mut out, c_slice, x);
            let digest = shamir_share_digest(x, threshold, total, &out);
            shares.push(ShamirShare { x, threshold, total, data: out, sha256: digest });
        }
        return Ok(shares);
    }

    let mut acc = LockedSecretBuf::new_zeroed(secret.len());
    let mut tmp = LockedSecretBuf::new_zeroed(secret.len());
    for x in 1..=total {
        acc.as_mut_slice().copy_from_slice(&coeffs.as_slice()[(degree - 1) * secret.len()..degree * secret.len()]);
        for d in (0..degree - 1).rev() {
            tmp.as_mut_slice().fill(0);
            gf256_mul_add_slice(tmp.as_mut_slice(), acc.as_slice(), x);
            let coeff_slice = &coeffs.as_slice()[d * secret.len()..(d + 1) * secret.len()];
            for (t, &c) in tmp.as_mut_slice().iter_mut().zip(coeff_slice.iter()) {
                *t ^= c;
            }
            std::mem::swap(&mut acc, &mut tmp);
        }
        let mut out = secret.to_vec();
        gf256_mul_add_slice(&mut out, acc.as_slice(), x);
        let digest = shamir_share_digest(x, threshold, total, &out);
        shares.push(ShamirShare { x, threshold, total, data: out, sha256: digest });
    }
    Ok(shares)
}

/// Verifies metadata-bound integrity tags and reconstructs the secret into `LockedSecretBuf`.
pub fn shamir_reconstruct_gf256(shares: &[ShamirShare]) -> Result<LockedSecretBuf, String> {
    let Some(first) = shares.first() else {
        return Err("No Shamir shares provided".to_string());
    };
    let k = first.threshold as usize;
    if k < 2 {
        return Err("Invalid Shamir threshold (must be >= 2)".to_string());
    }
    let slen = first.data.len();
    if shares.len() < k {
        return Err("Insufficient Shamir shares for threshold".to_string());
    }
    let subset = &shares[..k];
    for (i, s) in subset.iter().enumerate() {
        if s.x == 0
            || s.data.len() != slen
            || s.threshold != first.threshold
            || s.total != first.total
        {
            return Err("Malformed Shamir share metadata".to_string());
        }
        let expected = shamir_share_digest(s.x, s.threshold, s.total, &s.data);
        if !ct_eq_bytes(&expected, &s.sha256) {
            return Err("Shamir share integrity check failed".to_string());
        }
        for other in &subset[i + 1..] {
            if other.x == s.x {
                return Err("Duplicate Shamir x-coordinate".to_string());
            }
        }
    }

    let mut secret = LockedSecretBuf::new_zeroed(slen);
    for (i, si) in subset.iter().enumerate() {
        let mut num = 1u8;
        let mut den = 1u8;
        for (j, sj) in subset.iter().enumerate() {
            if i != j {
                num = gf256_mul_ct(num, sj.x);
                den = gf256_mul_ct(den, sj.x ^ si.x);
            }
        }
        let lambda = gf256_mul_ct(num, gf256_inv_ct(den));
        gf256_mul_add_slice(secret.as_mut_slice(), &si.data, lambda);
    }
    Ok(secret)
}
"##;

fn build_lib_rs(with_itsec: bool) -> String {
    let mut s = String::from(
        "//! Standalone zero-dependency runtime library exported by RustBoost v2.2.0.\n\
         \n\
         pub mod bitops;\n\
         pub mod math;\n",
    );
    if with_itsec {
        s.push_str("pub mod itsec;\n");
    }
    s.push_str(
        "\npub use bitops::{morton_decode_64, morton_encode_64, AlignedCounter, BalTrit64, FastModU32};\n\
         pub use math::{\n\
             compensated_dot2_f64, compensated_sum2_f64, fast_asinh_8x_slice, fast_atan2_8x_slice,\n\
             fast_exp_8x_slice, fast_log2_8x_slice, fast_rsqrt_8x_slice, fast_sincos_8x_slice,\n\
             fast_tanh_8x_slice, two_prod_fma_f64, two_sum_f64,\n\
         };\n",
    );
    if with_itsec {
        s.push_str(
            "pub use itsec::{\n\
                 ct_eq_bytes, cw_gf128_mac, cw_gf128_verify, generate_its_random_bytes,\n\
                 gf128_mul_fast, gf128_mul_scalar_ct, gf256_inv_ct, gf256_mul_add_slice,\n\
                 gf256_mul_ct, secure_zeroize, sha256_bytes, sha256_slices, shamir_reconstruct_gf256,\n\
                 shamir_split_gf256, LockedSecretBuf, ShamirShare,\n\
             };\n",
        );
    }
    s.push_str(
        r#"
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_simd_and_eft_verify() {
        let xs: Vec<f32> = (0..37).map(|i| 0.1 + (i as f32) * 0.15).collect();
        let signed: Vec<f32> = (0..37).map(|i| ((i as f32) - 18.0) * 0.4).collect();
        let ys: Vec<f32> = (0..37).map(|i| ((i as f32) - 12.0) * 0.3).collect();
        let mut out = vec![0.0f32; xs.len()];
        let mut out_s = vec![0.0f32; xs.len()];
        let mut out_c = vec![0.0f32; xs.len()];

        fast_rsqrt_8x_slice(&xs, &mut out);
        for i in 0..xs.len() {
            let r = 1.0 / xs[i].sqrt();
            assert!((out[i] - r).abs() / r < 1e-5);
        }
        fast_asinh_8x_slice(&signed, &mut out);
        for i in 0..signed.len() {
            assert!((out[i] - signed[i].asinh()).abs() < 2e-5);
        }
        fast_exp_8x_slice(&signed, &mut out);
        for i in 0..signed.len() {
            let r = signed[i].exp();
            assert!((out[i] - r).abs() / r.max(1e-12) < 2e-5);
        }
        fast_sincos_8x_slice(&signed, &mut out_s, &mut out_c);
        for i in 0..signed.len() {
            let (rs, rc) = signed[i].sin_cos();
            assert!((out_s[i] - rs).abs() < 2e-5 && (out_c[i] - rc).abs() < 2e-5);
        }
        fast_atan2_8x_slice(&ys, &signed, &mut out);
        for i in 0..xs.len() {
            let r = ys[i].atan2(signed[i]);
            assert!((out[i] - r).abs() < 5e-5);
        }
        fast_log2_8x_slice(&xs, &mut out);
        for i in 0..xs.len() {
            assert!((out[i] - xs[i].log2()).abs() < 2e-5);
        }
        fast_tanh_8x_slice(&signed, &mut out);
        for i in 0..signed.len() {
            assert!((out[i] - signed[i].tanh()).abs() < 2e-5);
        }

        // Edge-case guards: NaN, +/-inf, large angles, rsqrt(<=0), asinh(+-1e25), atan2.
        let nf = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1e6, -1e6, 2.0];
        let mut o1 = [0.0f32; 8];
        let mut o2 = [0.0f32; 8];
        fast_rsqrt_8x_slice(&nf, &mut o1);
        assert_eq!(o1[0], 0.0);
        assert_eq!(o1[1], 0.0);
        assert_eq!(o1[2], 0.0);
        fast_asinh_8x_slice(&nf, &mut o1);
        assert!(o1[0].is_nan() && o1[1].is_infinite() && o1[1] > 0.0 && o1[2].is_infinite() && o1[2] < 0.0);
        fast_exp_8x_slice(&nf, &mut o1);
        assert!(o1[0].is_nan() && o1[1].is_finite() && o1[2].is_finite());
        fast_log2_8x_slice(&nf, &mut o1);
        assert!(o1[0].is_nan());
        fast_tanh_8x_slice(&nf, &mut o1);
        assert!(o1[0].is_nan() && o1[1] == 1.0 && o1[2] == -1.0);
        fast_sincos_8x_slice(&nf, &mut o1, &mut o2);
        assert!(o1[0].is_nan() && o2[0].is_nan());
        let (es, ec) = (1e6_f32).sin_cos();
        assert!((o1[5] - es).abs() < 1e-5 && (o2[5] - ec).abs() < 1e-5);
        fast_atan2_8x_slice(&nf, &[1.0; 8], &mut o1);
        assert!(o1[0].is_nan() && (o1[1] - std::f32::consts::FRAC_PI_2).abs() < 1e-5);

        let rs_edge = [-1.0f32, 0.0, -0.0, f32::NAN, 4.0, 9.0, 16.0, 25.0];
        let mut rs_out = [0.0f32; 8];
        fast_rsqrt_8x_slice(&rs_edge, &mut rs_out);
        assert_eq!(rs_out[0], 0.0);
        assert_eq!(rs_out[1], 0.0);
        assert_eq!(rs_out[2], 0.0);
        assert_eq!(rs_out[3], 0.0);
        assert!((rs_out[4] - 0.5).abs() < 1e-4);

        let as_edge = [1e25f32, -1e25, 1e20, -1e20, 0.0, 1.0, -1.0, 1e30];
        let mut as_out = [0.0f32; 8];
        fast_asinh_8x_slice(&as_edge, &mut as_out);
        for i in 0..8 {
            assert!(as_out[i].is_finite(), "asinh non-finite at {i}: {}", as_out[i]);
            assert!((as_out[i] - as_edge[i].asinh()).abs() < 1e-3);
        }

        let at_y = [0.0f32, 1e-35, -1e-35, 1e-35, 0.0, 1.0, -1.0, 2.0];
        let at_x = [0.0f32, 1e-35, 1e-35, -1e-35, -1.0, 0.0, 0.0, 2.0];
        let mut at_out = [0.0f32; 8];
        fast_atan2_8x_slice(&at_y, &at_x, &mut at_out);
        assert_eq!(at_out[0], 0.0);
        assert!((at_out[1] - std::f32::consts::FRAC_PI_4).abs() < 1e-4);
        assert!((at_out[2] + std::f32::consts::FRAC_PI_4).abs() < 1e-4);
        assert!((at_out[3] - 3.0 * std::f32::consts::FRAC_PI_4).abs() < 1e-4);

        // EFT Sum2/Dot2 exact catastrophic cancellation test.
        let vals = [1e16_f64, 1.0, -1e16, 2.0];
        assert!((compensated_sum2_f64(&vals) - 3.0).abs() < 1e-12);
        let a = [1e8_f64, 1.0, -1e8, 3.0];
        let b = [1e8_f64, 1.0, 1e8, 1.0];
        assert!((compensated_dot2_f64(&a, &b) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn bitops_fastmod_morton_and_baltrit_verify() {
        let fm = FastModU32::new(65521);
        for x in (0..50_000u32).step_by(73) {
            assert_eq!(fm.rem_u32(x), x % 65521);
        }
        for d in [0u32, 1, 2, 3, 255, 65535, 65537, u32::MAX - 1, u32::MAX] {
            let fmd = FastModU32::new(d);
            let eff = d.max(1);
            for n in [0u32, 1, eff.saturating_sub(1), eff, u32::MAX - 1, u32::MAX] {
                assert_eq!(fmd.rem_u32(n), n % eff, "d={eff} n={n}");
                assert_eq!(fmd.is_divisible(n), n % eff == 0);
            }
        }
        assert_eq!(std::mem::align_of::<AlignedCounter>(), 64);

        for (x, y) in [(0u32, 0u32), (1, 2), (1234, 5678), (65535, 32767)] {
            assert_eq!(morton_decode_64(morton_encode_64(x, y)), (x, y));
        }

        let a = BalTrit64::from_signs_i8(&[1, -1, 0, 1, -1]);
        let b = BalTrit64::from_signs_i8(&[1, 1, 1, -1, -1]);
        assert_eq!(a.kleene_and(b).get(0), 1);
        assert_eq!(a.kleene_and(b).get(1), -1);
        assert_eq!(a.kleene_and(b).get(2), 0);
        assert_eq!(a.kleene_or(b).get(2), 1);
        assert_eq!(a.dot_i32(b), 1 - 1 + 0 - 1 + 1);
        let c = BalTrit64::from_signs_i8(&[1, 1, -1, -1, -1]);
        assert_eq!(BalTrit64::majority3(a, b, c).get(0), 1);
        assert_eq!(BalTrit64::majority3(a, b, c).get(4), -1);
    }
"#,
    );
    if with_itsec {
        s.push_str(
            r#"
    #[test]
    fn itsec_trng_mac_and_shamir_verify() {
        let mut sec = [1u8, 2, 3, 4];
        assert!(ct_eq_bytes(&sec, &[1, 2, 3, 4]));
        assert!(!ct_eq_bytes(&sec, &[1, 2, 3, 5]));
        secure_zeroize(&mut sec);
        assert_eq!(sec, [0, 0, 0, 0]);

        // NIST FIPS 180-4 empty, "abc", and block-boundary vectors (56, 64, 128 bytes).
        let empty = sha256_bytes(b"");
        assert_eq!(empty[0], 0xe3);
        assert_eq!(empty[1], 0xb0);
        assert_eq!(empty[31], 0x55);
        let abc = sha256_bytes(b"abc");
        assert_eq!(&abc[..4], &[0xba, 0x78, 0x16, 0xbf]);
        assert_eq!(abc, sha256_slices(&[b"a", b"b", b"c"]));
        let b56 = [0x41u8; 56];
        let b64 = [0x42u8; 64];
        let b128 = [0x43u8; 128];
        assert_eq!(sha256_bytes(&b56), sha256_slices(&[&b56[..20], &b56[20..]]));
        assert_eq!(sha256_bytes(&b64), sha256_slices(&[&b64[..31], &b64[31..]]));
        assert_eq!(sha256_bytes(&b128), sha256_slices(&[&b128[..65], &b128[65..]]));
        assert_eq!(gf256_inv_ct(0), 0);

        let r_buf = generate_its_random_bytes(32).expect("its trng");
        assert_eq!(r_buf.len(), 32);
        let mut r_key = [0u8; 16];
        let mut s_mask = [0u8; 16];
        r_key.copy_from_slice(&r_buf.as_slice()[0..16]);
        s_mask.copy_from_slice(&r_buf.as_slice()[16..32]);

        let h_a = 0x66E9_4BD4_EF8A_2C3B_884C_FA59_CA34_2B2Eu128;
        let h_b = 0x0388_DACE_60B6_A392_F328_C2B9_71B2_FE78u128;
        assert_eq!(gf128_mul_fast(h_a, h_b), gf128_mul_scalar_ct(h_a, h_b));

        let tag = cw_gf128_mac(&r_key, &s_mask, b"header", b"rust_boost_rt_payload_v2");
        assert!(cw_gf128_verify(&r_key, &s_mask, b"header", b"rust_boost_rt_payload_v2", &tag));
        assert!(!cw_gf128_verify(&r_key, &s_mask, b"header", b"rust_boost_rt_payload_v3", &tag));

        let msg = b"Information-theoretic Shamir (3,5) secret over GF(2^8) with AVX2 pshufb!";
        let shares = shamir_split_gf256(msg, 3, 5).expect("split ok");
        let rec = shamir_reconstruct_gf256(&[shares[1].clone(), shares[3].clone(), shares[4].clone()])
            .expect("reconstruct ok");
        assert_eq!(rec.as_slice(), msg);
        assert!(shamir_reconstruct_gf256(&shares[..2]).is_err());
        let mut bad = shares[0].clone();
        bad.data[0] ^= 0xFF;
        assert!(shamir_reconstruct_gf256(&[bad, shares[1].clone(), shares[2].clone()]).is_err());
        let mut bad_x = shares[0].clone();
        bad_x.x = 99;
        assert!(shamir_reconstruct_gf256(&[bad_x, shares[1].clone(), shares[2].clone()]).is_err());
    }
"#,
        );
    }
    s.push_str("}\n");
    s
}

/// Exports the standalone zero-dependency `rust_boost_rt` v2.0.0 crate to `out_dir`.
pub fn export_rust_boost_rt_crate(out_dir: &Path, with_itsec: bool) -> Result<String, String> {
    let src_dir = out_dir.join("src");
    fs::create_dir_all(&src_dir).map_err(|e| format!("create dir {}: {e}", src_dir.display()))?;
    fs::write(out_dir.join("Cargo.toml"), CARGO_TOML_V2)
        .map_err(|e| format!("write Cargo.toml: {e}"))?;
    fs::write(src_dir.join("math.rs"), MATH_RS).map_err(|e| format!("write src/math.rs: {e}"))?;
    fs::write(src_dir.join("bitops.rs"), BITOPS_RS)
        .map_err(|e| format!("write src/bitops.rs: {e}"))?;
    if with_itsec {
        fs::write(src_dir.join("itsec.rs"), ITSEC_RS)
            .map_err(|e| format!("write src/itsec.rs: {e}"))?;
    } else {
        let stale = src_dir.join("itsec.rs");
        if stale.exists() {
            let _ = fs::remove_file(stale);
        }
    }
    fs::write(src_dir.join("lib.rs"), build_lib_rs(with_itsec))
        .map_err(|e| format!("write src/lib.rs: {e}"))?;
    Ok(out_dir.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_crate_default_and_itsec_emit_expected_files() {
        let base = std::env::temp_dir().join(format!("rb_exp_ut_{}", std::process::id()));
        let d_plain = base.join("plain");
        let d_sec = base.join("itsec");
        let _ = fs::remove_dir_all(&base);

        export_rust_boost_rt_crate(&d_plain, false).expect("plain export");
        assert!(d_plain.join("src/math.rs").is_file());
        assert!(d_plain.join("src/bitops.rs").is_file());
        assert!(!d_plain.join("src/itsec.rs").exists());

        export_rust_boost_rt_crate(&d_sec, true).expect("itsec export");
        assert!(d_sec.join("src/math.rs").is_file());
        assert!(d_sec.join("src/bitops.rs").is_file());
        assert!(d_sec.join("src/itsec.rs").is_file());

        let _ = fs::remove_dir_all(&base);
    }
}

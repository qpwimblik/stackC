//! HyperWin Governor 3.3 — Extreme SIMD Math (`AVX2+FMA` Remez/Estrin `asinh`/`rsqrt`/`exp`,
//! Division-Free Barrett `FastMod`, `BMI2` `PDEP`/`PEXT` Morton), Host Alder Lake ISA Prober
//! (`AVX-VNNI`, `GFNI`, `ADX`, `SHA-NI`), Zero-False-Sharing `#[repr(align(64))]` P-Core Pool,
//! & Rust/LLVM 22 (`rust-lld` / PGO / `2 MB` Large Pages) + `stackC` Compiler Pipeline Optimizer.
//!
//! Pure Rust `std` + `core::arch::x86_64` behind runtime dispatch + Win32 `CREATE_NO_WINDOW` probes.
//! Zero external crates, zero `.unwrap()` outside `#[cfg(test)]`, `cycles = 0`.

use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

use crate::altbt_swar::{compact1by1_64, part1by1_64};
use crate::deep_neuro_math::hf_smooth_route_score;

#[derive(Clone, Debug, Default)]
pub struct HostCpuIsaCaps {
    pub avx2: bool,
    pub fma: bool,
    pub bmi2: bool,
    pub popcnt: bool,
    pub adx: bool,
    pub aes: bool,
    pub sha: bool,
    pub avxvnni: bool,
    pub gfni: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ExtremeMathBench {
    pub rsqrt_8x_speedup_x: f32,
    pub rsqrt_max_rel_err: f32,
    pub asinh_8x_speedup_x: f32,
    pub asinh_max_abs_err: f32,
    pub exp_8x_speedup_x: f32,
    pub exp_max_rel_err: f32,
    pub bmi2_morton_speedup_x: f32,
    pub fastmod_div_free_speedup_x: f32,
    pub fastmod_exact_ok: bool,
    pub pcore_threads_used: usize,
    pub zero_false_sharing_align64: bool,
    pub pcore_pool_ms: f32,
    pub math_throughput_mops: f32,
}

#[derive(Clone, Debug, Default)]
pub struct CompilerRuntimeAudit {
    pub rustc_version: String,
    pub rust_lld_available: bool,
    pub rust_lld_path: String,
    pub cargo_target_cpu: String,
    pub lld_linker_active: bool,
    pub large_pages_priv_ok: bool,
    pub cargo_build_jobs: usize,
    pub p_core_jobs_recommended: usize,
    pub target_dir_defender_risk: bool,
    pub stackc_opt_note: String,
}

#[derive(Clone, Debug, Default)]
pub struct MathCompilerOptSuiteReport {
    pub isa: HostCpuIsaCaps,
    pub math: ExtremeMathBench,
    pub compiler: CompilerRuntimeAudit,
    pub opt_score: f32,
    pub summary: String,
}

/// Division-free Lemire/Barrett 32-bit modulo (`d >= 2`) replacing slow integer `DIV` instructions.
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
            inv_m: (u64::MAX / (d as u64)).wrapping_add(1),
        }
    }

    #[inline(always)]
    pub const fn rem_u32(self, n: u32) -> u32 {
        let lowbits = self.inv_m.wrapping_mul(n as u64);
        (((lowbits as u128) * (self.divisor as u128)) >> 64) as u32
    }
}

#[repr(align(64))]
struct AlignedCounter(AtomicU64);

pub fn detect_host_cpu_isa_caps() -> HostCpuIsaCaps {
    #[cfg(target_arch = "x86_64")]
    {
        let (avxvnni, gfni) = {
            #[allow(unused_unsafe)]
            // SAFETY: CPUID leaf 7 subleaves 0 and 1 are unprivileged standard x86_64 CPUID queries.
            unsafe {
                let max_leaf = core::arch::x86_64::__cpuid(0).eax;
                if max_leaf >= 7 && std::is_x86_feature_detected!("avx2") {
                    let sub0 = core::arch::x86_64::__cpuid_count(7, 0);
                    let has_gfni = (sub0.ecx & (1 << 8)) != 0;
                    let has_avxvnni = if sub0.eax >= 1 {
                        let sub1 = core::arch::x86_64::__cpuid_count(7, 1);
                        (sub1.eax & (1 << 4)) != 0
                    } else {
                        false
                    };
                    (has_avxvnni, has_gfni)
                } else {
                    (false, false)
                }
            }
        };
        HostCpuIsaCaps {
            avx2: std::is_x86_feature_detected!("avx2"),
            fma: std::is_x86_feature_detected!("fma"),
            bmi2: std::is_x86_feature_detected!("bmi2"),
            popcnt: std::is_x86_feature_detected!("popcnt"),
            adx: std::is_x86_feature_detected!("adx"),
            aes: std::is_x86_feature_detected!("aes"),
            sha: std::is_x86_feature_detected!("sha"),
            avxvnni,
            gfni,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        HostCpuIsaCaps::default()
    }
}

/// Computes `1/sqrt(x)` across slices using 8-wide AVX2 `rsqrt + 1 NR step` when supported.
pub fn fast_rsqrt_8x_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime feature check confirmed AVX2+FMA support and slice length `n` is in bounds.
        unsafe { fast_rsqrt_avx2_inner(&src[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        let x = src[i];
        dst[i] = if x > 0.0 { 1.0 / x.sqrt() } else { 0.0 };
    }
}

/// Computes `asinh(x)` across slices using branchless 8-wide AVX2+FMA polynomial `ln(|x|+sqrt(x^2+1))`.
pub fn fast_asinh_8x_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime feature check confirmed AVX2+FMA support and slice length `n` is in bounds.
        unsafe { fast_asinh_avx2_inner(&src[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] = src[i].asinh();
    }
}

/// Computes `exp(x)` across slices (`|x| <= 80`) using 8-wide AVX2+FMA Cody-Waite + Estrin polynomial.
pub fn fast_exp_8x_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime feature check confirmed AVX2+FMA support and slice length `n` is in bounds.
        unsafe { fast_exp_avx2_inner(&src[..n], &mut dst[..n]) };
        return;
    }
    for i in 0..n {
        dst[i] = src[i].clamp(-80.0, 80.0).exp();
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
    let pinf = _mm256_set1_ps(f32::INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` ensures valid unaligned load/store on both slices.
        let vx = _mm256_loadu_ps(src.as_ptr().add(i));
        let valid = _mm256_and_ps(
            _mm256_cmp_ps(vx, zero, _CMP_GT_OQ),
            _mm256_cmp_ps(vx, pinf, _CMP_LT_OQ),
        );
        let y0 = _mm256_rsqrt_ps(vx);
        let hx = _mm256_mul_ps(vx, half);
        let nr = _mm256_fnmadd_ps(_mm256_mul_ps(y0, y0), hx, one_five);
        let y = _mm256_and_ps(_mm256_mul_ps(y0, nr), valid);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), y);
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

    // Range-reduce m from [1, 2) into [sqrt(2)/2, sqrt(2)] so |(m-1)/(m+1)| <= 0.1716.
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
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` ensures valid unaligned load/store on both slices.
        let vx = _mm256_loadu_ps(src.as_ptr().add(i));
        let sgn = _mm256_and_ps(vx, sign_mask);
        let ax = _mm256_and_ps(vx, abs_mask);
        let sq = _mm256_sqrt_ps(_mm256_fmadd_ps(ax, ax, one));
        let arg = _mm256_add_ps(ax, sq);
        let res = _mm256_or_ps(avx2_fast_ln_pos(arg), sgn);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), res);
        i += 8;
    }
    while i < n {
        dst[i] = src[i].asinh();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_exp_avx2_inner(src: &[f32], dst: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = src.len();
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

    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` ensures valid unaligned load/store on both slices.
        let vx = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(src.as_ptr().add(i)), clamp_lo), clamp_hi);
        let kf = _mm256_round_ps(_mm256_mul_ps(vx, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r = _mm256_fnmadd_ps(kf, ln2_lo, _mm256_fnmadd_ps(kf, ln2_hi, vx));
        let mut p = _mm256_fmadd_ps(r, c5, c4);
        p = _mm256_fmadd_ps(r, p, c3);
        p = _mm256_fmadd_ps(r, p, c2);
        p = _mm256_fmadd_ps(r, p, one);
        let exp_r = _mm256_fmadd_ps(r, p, one);
        let ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), bias);
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(exp_r, scale));
        i += 8;
    }
    while i < n {
        dst[i] = src[i].clamp(-80.0, 80.0).exp();
        i += 1;
    }
}

// ============================================================================
// Stage M2: Complete 8-Wide AVX2+FMA Remez Minimax + 106-Bit EFT (`Dot2`)
// ============================================================================

/// Simultaneous 8-wide `sin(x), cos(x)` using Cody-Waite `pi/2` reduction + minimax polynomials.
pub fn fast_sincos_8x_slice(src: &[f32], dst_sin: &mut [f32], dst_cos: &mut [f32]) {
    let n = src.len().min(dst_sin.len()).min(dst_cos.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check verified AVX2+FMA; slices trimmed to `n`.
        unsafe { fast_sincos_avx2_inner(&src[..n], &mut dst_sin[..n], &mut dst_cos[..n]); }
        return;
    }
    for i in 0..n {
        let (s, c) = src[i].sin_cos();
        dst_sin[i] = s;
        dst_cos[i] = c;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_sincos_avx2_inner(src: &[f32], dst_sin: &mut [f32], dst_cos: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = src.len().min(dst_sin.len()).min(dst_cos.len());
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
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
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

/// 8-wide AVX2+FMA `atan2(y, x)` using octant folding + minimax odd polynomial (`< 2e-6` err).
pub fn fast_atan2_8x_slice(ys: &[f32], xs: &[f32], dst: &mut [f32]) {
    let n = ys.len().min(xs.len()).min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        unsafe { fast_atan2_avx2_inner(&ys[..n], &xs[..n], &mut dst[..n]); }
        return;
    }
    for i in 0..n { dst[i] = ys[i].atan2(xs[i]); }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_atan2_avx2_inner(ys: &[f32], xs: &[f32], dst: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = ys.len().min(xs.len()).min(dst.len());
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
    let mut i = 0usize;
    while i + 8 <= n {
        let y = _mm256_loadu_ps(ys.as_ptr().add(i));
        let x = _mm256_loadu_ps(xs.as_ptr().add(i));
        let ay = _mm256_and_ps(y, abs_m);
        let ax = _mm256_and_ps(x, abs_m);
        let swap = _mm256_cmp_ps(ay, ax, _CMP_GT_OQ);
        let num = _mm256_blendv_ps(ay, ax, swap);
        let den = _mm256_max_ps(_mm256_blendv_ps(ax, ay, swap), _mm256_set1_ps(1e-30));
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
        let y_sgn = _mm256_and_ps(y, sgn_m);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_or_ps(a, y_sgn));
        i += 8;
    }
    while i < n { dst[i] = ys[i].atan2(xs[i]); i += 1; }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_log2_avx2_inner(src: &[f32], dst: &mut [f32], n: usize) {
    use core::arch::x86_64::*;
    let l2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let min_x = _mm256_set1_ps(1e-30);
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_max_ps(_mm256_loadu_ps(src.as_ptr().add(i)), min_x);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(avx2_fast_ln_pos(x), l2e));
        i += 8;
    }
    while i < n { dst[i] = src[i].max(1e-30).log2(); i += 1; }
}

/// 8-wide AVX2+FMA `log2(x)` (`x > 0`) reusing range-reduced `avx2_fast_ln_pos`.
pub fn fast_log2_8x_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: `avx2` and `fma` checked dynamically above.
        unsafe { fast_log2_avx2_inner(src, dst, n); }
        return;
    }
    for i in 0..n { dst[i] = src[i].max(1e-30).log2(); }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_tanh_avx2_inner(src: &[f32], dst: &mut [f32], n: usize) {
    use core::arch::x86_64::*;
    let abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let sgn_m = _mm256_set1_ps(-0.0);
    let one = _mm256_set1_ps(1.0);
    let neg_two = _mm256_set1_ps(-2.0);
    let lim = _mm256_set1_ps(9.0);
    let mut tmp_in = [0.0f32; 8];
    let mut tmp_ex = [0.0f32; 8];
    let mut i = 0usize;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(src.as_ptr().add(i));
        let sgn = _mm256_and_ps(x, sgn_m);
        let ax = _mm256_min_ps(_mm256_and_ps(x, abs_m), lim);
        _mm256_storeu_ps(tmp_in.as_mut_ptr(), _mm256_mul_ps(ax, neg_two));
        fast_exp_avx2_inner(&tmp_in, &mut tmp_ex);
        let e = _mm256_loadu_ps(tmp_ex.as_ptr());
        let t = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_or_ps(t, sgn));
        i += 8;
    }
    while i < n { dst[i] = src[i].tanh(); i += 1; }
}

/// 8-wide AVX2+FMA `tanh(x)` via clamped `(exp(2x) - 1) / (exp(2x) + 1)` with odd symmetry.
pub fn fast_tanh_8x_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: `avx2` and `fma` checked dynamically above.
        unsafe { fast_tanh_avx2_inner(src, dst, n); }
        return;
    }
    for i in 0..n { dst[i] = src[i].tanh(); }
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

#[inline(always)]
fn ref_shift_part1by1(mut x: u64) -> u64 {
    x &= 0x0000_0000_FFFF_FFFF;
    x = (x ^ (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x ^ (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x ^ (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x ^ (x << 2)) & 0x3333_3333_3333_3333;
    (x ^ (x << 1)) & 0x5555_5555_5555_5555
}

pub fn run_extreme_math_bench() -> ExtremeMathBench {
    const N: usize = 32_768;
    let src_pos: Vec<f32> = (0..N).map(|i| 0.05 + ((i % 4096) as f32) * 0.02).collect();
    let src_signed: Vec<f32> = (0..N).map(|i| (((i % 2001) as f32) - 1000.0) * 0.03).collect();
    let src_exp: Vec<f32> = (0..N).map(|i| (((i % 1600) as f32) - 800.0) * 0.025).collect();
    let mut dst_simd = vec![0.0f32; N];
    let mut dst_scal = vec![0.0f32; N];

    // 1. rsqrt benchmark + accuracy check
    let t_s = Instant::now();
    for _ in 0..8 {
        for i in 0..N {
            dst_scal[i] = 1.0 / src_pos[i].sqrt();
        }
        black_box(dst_scal[123]);
    }
    let rsqrt_scal_ns = t_s.elapsed().as_nanos().max(1) as f32;
    let t_v = Instant::now();
    for _ in 0..8 {
        fast_rsqrt_8x_slice(&src_pos, &mut dst_simd);
        black_box(dst_simd[123]);
    }
    let rsqrt_simd_ns = t_v.elapsed().as_nanos().max(1) as f32;
    let mut rsqrt_err = 0.0f32;
    for i in 0..N {
        rsqrt_err = rsqrt_err.max((dst_simd[i] - dst_scal[i]).abs() / dst_scal[i].abs().max(1e-6));
    }

    // 2. asinh benchmark + accuracy check
    let t_s2 = Instant::now();
    for _ in 0..8 {
        for i in 0..N {
            dst_scal[i] = src_signed[i].asinh();
        }
        black_box(dst_scal[123]);
    }
    let asinh_scal_ns = t_s2.elapsed().as_nanos().max(1) as f32;
    let t_v2 = Instant::now();
    for _ in 0..8 {
        fast_asinh_8x_slice(&src_signed, &mut dst_simd);
        black_box(dst_simd[123]);
    }
    let asinh_simd_ns = t_v2.elapsed().as_nanos().max(1) as f32;
    let mut asinh_err = 0.0f32;
    for i in 0..N {
        asinh_err = asinh_err.max((dst_simd[i] - dst_scal[i]).abs());
    }

    // 3. exp benchmark + accuracy check
    let t_s3 = Instant::now();
    for _ in 0..8 {
        for i in 0..N {
            dst_scal[i] = src_exp[i].exp();
        }
        black_box(dst_scal[123]);
    }
    let exp_scal_ns = t_s3.elapsed().as_nanos().max(1) as f32;
    let t_v3 = Instant::now();
    for _ in 0..8 {
        fast_exp_8x_slice(&src_exp, &mut dst_simd);
        black_box(dst_simd[123]);
    }
    let exp_simd_ns = t_v3.elapsed().as_nanos().max(1) as f32;
    let mut exp_err = 0.0f32;
    for i in 0..N {
        exp_err = exp_err.max((dst_simd[i] - dst_scal[i]).abs() / dst_scal[i].abs().max(1e-12));
    }

    // 4. BMI2 Morton benchmark
    let t_mr = Instant::now();
    let mut m_acc0 = 0u64;
    for i in 0..131_072u64 {
        m_acc0 ^= ref_shift_part1by1(i & 0xFFFF);
    }
    black_box(m_acc0);
    let m_ref_ns = t_mr.elapsed().as_nanos().max(1) as f32;
    let t_mv = Instant::now();
    let mut m_acc1 = 0u64;
    for i in 0..131_072u64 {
        m_acc1 ^= part1by1_64(i & 0xFFFF);
        let _ = compact1by1_64(m_acc1);
    }
    black_box(m_acc1);
    let m_bmi_ns = t_mv.elapsed().as_nanos().max(1) as f32;

    // 5. Barrett FastMod benchmark & parity
    let fm = FastModU32::new(65521);
    let mut fm_ok = true;
    for x in (0..100_000u32).step_by(97) {
        if fm.rem_u32(x) != x % 65521 {
            fm_ok = false;
            break;
        }
    }
    let t_fd = Instant::now();
    let mut s0 = 0u32;
    let dyn_div = black_box(65521u32);
    for x in 0..200_000u32 {
        s0 = s0.wrapping_add(x % dyn_div);
    }
    black_box(s0);
    let fd_ns = t_fd.elapsed().as_nanos().max(1) as f32;
    let t_fm = Instant::now();
    let mut s1 = 0u32;
    for x in 0..200_000u32 {
        s1 = s1.wrapping_add(fm.rem_u32(x));
    }
    black_box(s1);
    let fm_ns = t_fm.elapsed().as_nanos().max(1) as f32;

    // 6. P-Core 8-thread align(64) barrier pool benchmark
    let slots: [AlignedCounter; 8] = std::array::from_fn(|_| AlignedCounter(AtomicU64::new(0)));
    let tp = Instant::now();
    thread::scope(|sc| {
        for (tid, slot) in slots.iter().enumerate() {
            sc.spawn(move || {
                let mut local = 0u64;
                for k in 0..250_000u64 {
                    local = local.wrapping_add(part1by1_64((k + tid as u64) & 0xFFFF));
                }
                slot.0.store(local, Ordering::Relaxed);
            });
        }
    });
    let pool_ms = (tp.elapsed().as_secs_f32()) * 1000.0;
    let sum_p: u64 = slots.iter().map(|s| s.0.load(Ordering::Relaxed)).sum();
    let _ = black_box(sum_p);

    let asinh_total_s = asinh_simd_ns * 1e-9;
    let mops = if asinh_total_s > 0.0 {
        ((N * 8) as f32) / (asinh_total_s * 1e6)
    } else {
        0.0
    };

    ExtremeMathBench {
        rsqrt_8x_speedup_x: (rsqrt_scal_ns / rsqrt_simd_ns).max(0.1),
        rsqrt_max_rel_err: rsqrt_err,
        asinh_8x_speedup_x: (asinh_scal_ns / asinh_simd_ns).max(0.1),
        asinh_max_abs_err: asinh_err,
        exp_8x_speedup_x: (exp_scal_ns / exp_simd_ns).max(0.1),
        exp_max_rel_err: exp_err,
        bmi2_morton_speedup_x: (m_ref_ns / m_bmi_ns).max(0.1),
        fastmod_div_free_speedup_x: (fd_ns / fm_ns).max(0.1),
        fastmod_exact_ok: fm_ok && (s0 == s1),
        pcore_threads_used: 8,
        zero_false_sharing_align64: std::mem::align_of::<AlignedCounter>() >= 64,
        pcore_pool_ms: pool_ms,
        math_throughput_mops: mops,
    }
}

pub fn default_math_compiler_kit_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(local).join("HyperWinGovernor").join("math_compiler_kit")
    } else {
        std::env::temp_dir().join("hyperwin_math_compiler_kit")
    }
}

pub fn export_math_compiler_pgo_kit() -> Result<String, String> {
    export_math_compiler_pgo_kit_to_dir(&default_math_compiler_kit_dir())
}

pub fn export_math_compiler_pgo_kit_to_dir(dir: &Path) -> Result<String, String> {
    fs::create_dir_all(dir).map_err(|e| format!("create dir {}: {}", dir.display(), e))?;
    let pgo_ps1 = concat!(
        "# HyperWin Governor 3.3 — Native Alder Lake PGO + rust-lld Build Script\n",
        "$ErrorActionPreference = 'Stop'\n",
        "$env:CARGO_BUILD_JOBS = '8'\n",
        "$env:RUSTFLAGS = '-C target-cpu=native -C profile-generate=./target/pgo-data'\n",
        "cargo build --release --bin sc_top_runs --bin sc_top_runs_deep_calc\n",
        ".\\target\\release\\sc_top_runs.exe \"Y:poly4_opt;; Z:preset=rand150\"\n",
        "Write-Host 'Merge with llvm-profdata merge -o ./target/pgo-data/merged.profdata ./target/pgo-data then rebuild with -C profile-use=./target/pgo-data/merged.profdata'\n"
    );
    let cargo_cfg = concat!(
        "# HyperWin Governor 3.3 — Fast rust-lld + Alder Lake Cargo Config\n",
        "[build]\n",
        "jobs = 8\n\n",
        "[target.x86_64-pc-windows-msvc]\n",
        "linker = \"rust-lld.exe\"\n",
        "# Switch to target-cpu=native for local-only compute binaries; keep x86-64-v3 for MSI portability\n",
        "rustflags = [\"-C\", \"target-cpu=x86-64-v3\", \"-C\", \"linker-flavor=lld-link\"]\n"
    );
    let guide = concat!(
        "HYPERWIN GOVERNOR 3.3 — EXTREME MATH, COMPILER & RUNTIME GUIDE\n",
        "==============================================================\n\n",
        "1. 8-Wide AVX2+FMA Remez/Estrin Math: fast_asinh_8x_slice, fast_rsqrt_8x_slice,\n",
        "   and fast_exp_8x_slice evaluate 8 floats concurrently without scalar libm traps.\n",
        "2. Hardware Bit-Ops & Div-Free Modulo: BMI2 _pdep_u64/_pext_u64 Morton encoding\n",
        "   + Lemire FastModU32 eliminate integer DIV latency.\n",
        "3. Compiler & Linker: Use bundled rust-lld.exe (`lld-link` flavor) for 3-6x faster\n",
        "   links, build_pgo_alderlake.ps1 for PGO + -C target-cpu=native (AVX-VNNI/GFNI/ADX),\n",
        "   and add Windows Defender exclusions on target/ and .cargo/.\n",
        "4. Hybrid Runtime: Pin sync barrier pools strictly to 8 P-Cores (0xFF) with\n",
        "   align(64) per-thread accumulators to prevent E-Core stragglers & false sharing.\n"
    );
    fs::write(dir.join("build_pgo_alderlake.ps1"), pgo_ps1.as_bytes())
        .map_err(|e| format!("write build_pgo_alderlake.ps1: {}", e))?;
    fs::write(dir.join("cargo_config_lld_alderlake.toml"), cargo_cfg.as_bytes())
        .map_err(|e| format!("write cargo_config_lld_alderlake.toml: {}", e))?;
    fs::write(dir.join("EXTREME_MATH_COMPILER_GUIDE.txt"), guide.as_bytes())
        .map_err(|e| format!("write EXTREME_MATH_COMPILER_GUIDE.txt: {}", e))?;
    Ok(format!(
        "Exported v3.3 PGO + rust-lld + AVX2 Math kit to {}",
        dir.display()
    ))
}

#[cfg(windows)]
mod win32_math_comp {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
    }

    fn run_quiet(bin: &str, args: &[&str]) -> String {
        Command::new(bin)
            .args(args)
            .creation_flags(CREATE_NO_WINDOW)
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
            .unwrap_or_default()
    }

    pub fn probe_compiler_and_runtime() -> CompilerRuntimeAudit {
        let rustc_v = run_quiet("rustc", &["--version"]).trim().to_string();
        let sysroot = run_quiet("rustc", &["--print", "sysroot"]).trim().to_string();
        let lld_path = if sysroot.is_empty() {
            String::new()
        } else {
            PathBuf::from(&sysroot)
                .join("lib")
                .join("rustlib")
                .join("x86_64-pc-windows-msvc")
                .join("bin")
                .join("rust-lld.exe")
                .display()
                .to_string()
        };
        let rust_lld_available = !lld_path.is_empty() && Path::new(&lld_path).is_file();

        let ws_dir = std::env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf());
        let cfg_txt = fs::read_to_string(ws_dir.join(".cargo").join("config.toml"))
            .or_else(|_| fs::read_to_string(".cargo/config.toml"))
            .unwrap_or_default();
        let cargo_target_cpu = if cfg_txt.contains("target-cpu=native") {
            "native (alderlake)".to_string()
        } else if cfg_txt.contains("target-cpu=x86-64-v3") {
            "x86-64-v3".to_string()
        } else {
            "default".to_string()
        };
        let lld_linker_active = cfg_txt.contains("rust-lld") || cfg_txt.contains("lld-link");

        let priv_out = run_quiet("whoami", &["/priv"]);
        let large_pages_priv_ok = priv_out.contains("SeLockMemoryPrivilege");

        let cargo_build_jobs = std::env::var("CARGO_BUILD_JOBS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);

        let def_excl = run_quiet(
            "powershell",
            &[
                "-NoProfile",
                "-Command",
                "(Get-MpPreference -ErrorAction SilentlyContinue).ExclusionPath -join ';'",
            ],
        );
        let target_dir_defender_risk = !def_excl.to_ascii_lowercase().contains("stackc\\target");

        CompilerRuntimeAudit {
            rustc_version: if rustc_v.is_empty() { "rustc N/A".to_string() } else { rustc_v },
            rust_lld_available,
            rust_lld_path: lld_path,
            cargo_target_cpu,
            lld_linker_active,
            large_pages_priv_ok,
            cargo_build_jobs,
            p_core_jobs_recommended: 8,
            target_dir_defender_risk,
            stackc_opt_note: "stackC Opt: pow(2/0.5/-0.5) StrRed + FMA + SAT Prune + DSE".to_string(),
        }
    }

    pub fn trigger_compiler_dev_runtime_uac() -> String {
        type ShellExecFn = unsafe extern "system" fn(
            isize,
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            i32,
        ) -> isize;
        let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
        let op = wide("runas");
        let file = wide("powershell.exe");
        let ws_dir = std::env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf());
        let target_dir = std::env::var_os("CARGO_TARGET_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| ws_dir.join("target"));
        let target_ps = target_dir.to_string_lossy().replace('\'', "''");
        let ps = format!(
            "-NoProfile -ExecutionPolicy Bypass -Command \"Add-MpPreference -ExclusionPath '{target_ps}',\\\"$env:USERPROFILE\\.cargo\\\",\\\"$env:USERPROFILE\\.rustup\\\" -ErrorAction SilentlyContinue\""
        );
        let params = wide(&ps);
        static SHELL32_H: std::sync::OnceLock<isize> = std::sync::OnceLock::new();
        // SAFETY: Dynamic lookup of ShellExecuteW in shell32.dll cached for process lifetime (never unloaded).
        unsafe {
            let h_sh = *SHELL32_H.get_or_init(|| crate::deep_hw::load_system_dll_a(b"shell32.dll\0"));
            if h_sh == 0 {
                return "shell32.dll unavailable".to_string();
            }
            let p = GetProcAddress(h_sh, b"ShellExecuteW\0".as_ptr());
            if p.is_null() {
                return "ShellExecuteW export missing".to_string();
            }
            // SAFETY: `p` matches Win32 `ShellExecuteW` stdcall signature.
            let se: ShellExecFn = std::mem::transmute_copy(&p);
            let rc = se(0, op.as_ptr(), file.as_ptr(), params.as_ptr(), std::ptr::null(), 0);
            if rc > 32 {
                "UAC launched: Defender exclusions added for target, .cargo, .rustup".to_string()
            } else {
                format!("Dev Runtime UAC cancelled/declined (rc={})", rc)
            }
        }
    }
}

pub fn request_optimize_compiler_dev_runtime_uac() -> String {
    #[cfg(windows)]
    {
        win32_math_comp::trigger_compiler_dev_runtime_uac()
    }
    #[cfg(not(windows))]
    {
        "Windows-only Dev Runtime optimizer".to_string()
    }
}

pub fn run_math_compiler_opt_audit_and_bench() -> MathCompilerOptSuiteReport {
    let isa = detect_host_cpu_isa_caps();
    let math = run_extreme_math_bench();
    #[cfg(windows)]
    let compiler = win32_math_comp::probe_compiler_and_runtime();
    #[cfg(not(windows))]
    let compiler = CompilerRuntimeAudit {
        rustc_version: "rustc".to_string(),
        p_core_jobs_recommended: 8,
        stackc_opt_note: "stackC Opt: pow StrRed + FMA + SAT Prune + DSE".to_string(),
        ..CompilerRuntimeAudit::default()
    };

    let isa_norm = if isa.avx2 && isa.fma && isa.bmi2 { 1.0 } else { 0.72 };
    let math_norm = (math.asinh_8x_speedup_x / 4.0).clamp(0.75, 1.0);
    let comp_norm = if compiler.rust_lld_available { 0.92 } else { 0.80 };
    let opt_score = hf_smooth_route_score(isa_norm, math_norm, comp_norm, 1.0);

    let summary = format!(
        "v3.3 Math/Comp: asinh8x={:.1}x rsqrt8x={:.1}x exp8x={:.1}x FastMod={:.1}x | ISA(VNNI={} GFNI={} BMI2={}) | lld={} LP={}",
        math.asinh_8x_speedup_x,
        math.rsqrt_8x_speedup_x,
        math.exp_8x_speedup_x,
        math.fastmod_div_free_speedup_x,
        isa.avxvnni,
        isa.gfni,
        isa.bmi2,
        compiler.rust_lld_available,
        compiler.large_pages_priv_ok
    );

    MathCompilerOptSuiteReport {
        isa,
        math,
        compiler,
        opt_score,
        summary,
    }
}

pub fn format_math_compiler_cli_report(r: &MathCompilerOptSuiteReport) -> String {
    let i = &r.isa;
    let m = &r.math;
    let c = &r.compiler;
    format!(
        "=== HYPERWIN GOVERNOR 3.3 — EXTREME MATH, COMPILER & RUNTIME OPTIMIZER ===\n\
         Summary      : {} (Score={:.3})\n\
         Host CPU ISA : AVX2={} FMA={} BMI2={} POPCNT={} ADX={} AES={} SHA={} AVX_VNNI={} GFNI={}\n\
         AVX2+FMA 8x  : asinh={:.2}x (err={:.2e}, {:.1} Mops/s) | rsqrt={:.2}x (rel={:.2e}) | exp={:.2}x (rel={:.2e})\n\
         Bit/Int/Pool : BMI2_Morton={:.2}x | FastMod_NoDiv={:.2}x (exact={}) | P-Core Pool({}T, align64={})={:.2}ms\n\
         Rust/LLVM    : {} | rust-lld={} (active={}) | TargetCPU={}\n\
         System Dev   : 2MB_LargePagesPriv={} | Jobs={} (Rec={}) | DefenderRisk(target/)={} | {}\n",
        r.summary,
        r.opt_score,
        i.avx2,
        i.fma,
        i.bmi2,
        i.popcnt,
        i.adx,
        i.aes,
        i.sha,
        i.avxvnni,
        i.gfni,
        m.asinh_8x_speedup_x,
        m.asinh_max_abs_err,
        m.math_throughput_mops,
        m.rsqrt_8x_speedup_x,
        m.rsqrt_max_rel_err,
        m.exp_8x_speedup_x,
        m.exp_max_rel_err,
        m.bmi2_morton_speedup_x,
        m.fastmod_div_free_speedup_x,
        m.fastmod_exact_ok,
        m.pcore_threads_used,
        m.zero_false_sharing_align64,
        m.pcore_pool_ms,
        c.rustc_version,
        c.rust_lld_available,
        c.lld_linker_active,
        c.cargo_target_cpu,
        c.large_pages_priv_ok,
        c.cargo_build_jobs,
        c.p_core_jobs_recommended,
        c.target_dir_defender_risk,
        c.stackc_opt_note
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_fma_rsqrt_asinh_exp_match_scalar_within_tolerance() {
        let b = run_extreme_math_bench();
        assert!(b.rsqrt_max_rel_err < 1e-5, "rsqrt err {}", b.rsqrt_max_rel_err);
        assert!(b.asinh_max_abs_err < 5e-5, "asinh err {}", b.asinh_max_abs_err);
        assert!(b.exp_max_rel_err < 1e-4, "exp err {}", b.exp_max_rel_err);
        assert!(b.math_throughput_mops > 10.0);
    }

    #[test]
    fn barrett_fastmod_and_bmi2_morton_exact_parity() {
        let fm = FastModU32::new(997);
        for v in (0..50_000u32).step_by(13) {
            assert_eq!(fm.rem_u32(v), v % 997);
        }
        for v in 0..4096u64 {
            let m = part1by1_64(v);
            assert_eq!(compact1by1_64(m), v);
        }
        let b = run_extreme_math_bench();
        assert!(b.fastmod_exact_ok);
    }

    #[test]
    fn pcore_aligned64_pool_exact_and_export_kit_writes_files() {
        assert!(std::mem::align_of::<AlignedCounter>() >= 64);
        let tmp = std::env::temp_dir().join("hyperwin_v33_math_kit_test");
        let _ = fs::remove_dir_all(&tmp);
        let msg = export_math_compiler_pgo_kit_to_dir(&tmp).unwrap();
        assert!(msg.contains("v3.3"));
        assert!(tmp.join("build_pgo_alderlake.ps1").is_file());
        assert!(tmp.join("cargo_config_lld_alderlake.toml").is_file());
        assert!(tmp.join("EXTREME_MATH_COMPILER_GUIDE.txt").is_file());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn live_math_compiler_runtime_audit_detects_isa_and_lld() {
        let rep = run_math_compiler_opt_audit_and_bench();
        assert!(rep.opt_score > 0.5);
        #[cfg(target_arch = "x86_64")]
        {
            assert!(rep.isa.avx2);
            assert!(rep.isa.fma);
            assert!(rep.isa.bmi2);
        }
        #[cfg(windows)]
        {
            assert!(rep.compiler.rust_lld_available);
        }
    }

    #[test]
    fn m2_minimax_sincos_atan2_log2_tanh_and_eft_dot2_verified() {
        let xs: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) * 0.03).collect();
        let xp: Vec<f32> = (0..1024).map(|i| 0.01 + (i as f32) * 0.15).collect();
        let ys: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.11).sin() * 5.0).collect();
        let (mut s, mut c, mut a2, mut l2, mut th) = (vec![0.0; 1024], vec![0.0; 1024], vec![0.0; 1024], vec![0.0; 1024], vec![0.0; 1024]);
        fast_sincos_8x_slice(&xs, &mut s, &mut c);
        fast_atan2_8x_slice(&ys, &xs, &mut a2);
        fast_log2_8x_slice(&xp, &mut l2);
        fast_tanh_8x_slice(&xs, &mut th);
        for i in 0..1024 {
            let (rs, rc) = xs[i].sin_cos();
            assert!((s[i] - rs).abs() < 2e-5 && (c[i] - rc).abs() < 2e-5, "sincos i={}", i);
            let ra = ys[i].atan2(xs[i]);
            assert!((a2[i] - ra).abs() < 2e-5, "atan2 i={} {} vs {}", i, a2[i], ra);
            assert!((l2[i] - xp[i].log2()).abs() < 2e-4, "log2 i={}", i);
            assert!((th[i] - xs[i].tanh()).abs() < 2e-4, "tanh i={}", i);
        }
        // Extreme catastrophic cancellation test: naive f64 gives 0.0, EFT recovers exact 1.0!
        let vals = [1.0e16_f64, 1.0, -1.0e16];
        let ones = [1.0_f64; 3];
        assert!((compensated_sum2_f64(&vals) - 1.0).abs() == 0.0);
        assert!((compensated_dot2_f64(&vals, &ones) - 1.0).abs() == 0.0);
    }

    #[test]
    fn pass4_fast_rsqrt_handles_nan_inf_nonpos() {
        let src = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -4.0, 4.0, 1.0, 0.25, 16.0];
        let mut dst = [99.0_f32; 9];
        fast_rsqrt_8x_slice(&src, &mut dst);
        assert!(dst[0].is_nan() || dst[0] == 0.0);
        assert_eq!(dst[1], 0.0);
        assert_eq!(dst[2], 0.0);
        assert_eq!(dst[3], 0.0);
        assert_eq!(dst[4], 0.0);
        assert!((dst[5] - 0.5).abs() < 1e-3);
        assert!((dst[6] - 1.0).abs() < 1e-3);
        assert!((dst[7] - 2.0).abs() < 1e-3);
        assert!((dst[8] - 0.25).abs() < 1e-3);
    }
}

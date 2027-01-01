//! BloodBooster v1.3.0 — Leaf C-ABI Runtime & Blood FFI Exporter (`fan_out = 0`).
//!
//! Emits a zero-dependency C11 runtime (`blood_boost_rt.h`, `blood_boost_rt.c`) with:
//! - Lock-free atomic CPUID + OSXSAVE capability probing (`BB_CAP_POPCNT` included)
//! - Single-binary portable x86_64 runtime dispatch (NO `/arch:AVX2` required on MSVC and
//!   per-function `target(...)` attributes on Clang/GCC — zero `SIGILL` on pre-AVX2 CPUs!)
//! - All 7 8-wide AVX2+FMA math kernels (subnormal-safe `rsqrt`, alias-safe `sincos`,
//!   IEEE-754 `NaN`/`+/-inf`/`-0.0`/large-arg safe) + 4-wide AVX2+FMA 106-bit EFT `sum2`/`dot2`
//! - AI/SIMD linear algebra (`dot_f32`, `saxpy_f32`, `rmsnorm_f32`, `softmax_f32`),
//!   64-way `W1.58A8` `BalTrit64` GEMV with AVX2 `movemask` transpose, Goldilocks `F_p` multiply,
//!   16-lane `Poly4` Snake-Chebyshev SWAR, 32-byte AVX2 `xor_bytes`, BMI2 Morton Z-order,
//!   guarded `POPCNT` + SWAR fallback, flat & struct `FastModU32` & `BalTrit64`
//! - Optional `--with-itsec`: `VirtualLock`/`mlock` buffers, volatile zeroize, `volatile` CT-eq,
//!   zero-heap FIPS 180-4 SHA-256 (stack-wiped schedule), `RDSEED`+`RDTSC` / ARM64 monotonic TRNG,
//!   streaming reflected-domain `PCLMULQDQ` `GF(2^128)` Carter-Wegman MAC, and 32-wide AVX2 `pshufb` Shamir `(k, n)`
//! - Complete `blood_boost_rt.blood` FFI bindings, portable `build_ffi.ps1` & macOS/Linux `build_ffi.sh`.

use std::fs;
use std::path::Path;

fn build_header(with_itsec: bool) -> String {
    let mut h = String::from(
        "/* blood_boost_rt.h — Zero-dependency C-ABI runtime exported by BloodBooster v1.3.0 */\n\
         #ifndef BLOOD_BOOST_RT_H\n\
         #define BLOOD_BOOST_RT_H\n\
         #include <stddef.h>\n\
         #include <stdint.h>\n\n\
         #ifdef _WIN32\n\
           #ifdef BB_BUILD_DLL\n\
             #define BB_EXPORT __declspec(dllexport)\n\
           #else\n\
             #define BB_EXPORT\n\
           #endif\n\
         #else\n\
           #define BB_EXPORT __attribute__((visibility(\"default\")))\n\
         #endif\n\n\
         #ifdef __cplusplus\n\
         extern \"C\" {\n\
         #endif\n\n\
         #define BB_CAP_AVX2_FMA  1u\n\
         #define BB_CAP_BMI2      2u\n\
         #define BB_CAP_RDSEED    4u\n\
         #define BB_CAP_PCLMULQDQ 8u\n\
         #define BB_CAP_ITSEC     16u\n\
         #define BB_CAP_POPCNT    32u\n\n\
         typedef struct { uint32_t divisor; uint64_t inv_m; } bb_fastmod_u32_t;\n\
         typedef struct { uint64_t pos; uint64_t neg; } bb_baltrit64_t;\n\n\
         BB_EXPORT uint32_t bb_rt_caps(void);\n\
         BB_EXPORT void bb_fast_rsqrt_f32(const float* src, float* dst, size_t n);\n\
         BB_EXPORT void bb_fast_asinh_f32(const float* src, float* dst, size_t n);\n\
         BB_EXPORT void bb_fast_exp_f32(const float* src, float* dst, size_t n);\n\
         BB_EXPORT void bb_fast_sincos_f32(const float* src, float* dst_sin, float* dst_cos, size_t n);\n\
         BB_EXPORT void bb_fast_atan2_f32(const float* ys, const float* xs, float* dst, size_t n);\n\
         BB_EXPORT void bb_fast_log2_f32(const float* src, float* dst, size_t n);\n\
         BB_EXPORT void bb_fast_tanh_f32(const float* src, float* dst, size_t n);\n\
         BB_EXPORT double bb_sum2_f64(const double* xs, size_t n);\n\
         BB_EXPORT double bb_dot2_f64(const double* a, const double* b, size_t n);\n\
         BB_EXPORT bb_fastmod_u32_t bb_fastmod_u32_init(uint32_t divisor);\n\
         BB_EXPORT uint32_t bb_fastmod_u32_rem(bb_fastmod_u32_t fm, uint32_t n);\n\
         BB_EXPORT int bb_fastmod_u32_divisible(bb_fastmod_u32_t fm, uint32_t n);\n\
         BB_EXPORT uint64_t bb_fastmod_u32_inv(uint32_t divisor);\n\
         BB_EXPORT uint32_t bb_fastmod_u32_rem_raw(uint32_t divisor, uint64_t inv_m, uint32_t n);\n\
         BB_EXPORT uint64_t bb_morton_encode_64(uint32_t x, uint32_t y);\n\
         BB_EXPORT void bb_morton_decode_64(uint64_t z, uint32_t* out_x, uint32_t* out_y);\n\
         BB_EXPORT bb_baltrit64_t bb_baltrit_and(bb_baltrit64_t a, bb_baltrit64_t b);\n\
         BB_EXPORT bb_baltrit64_t bb_baltrit_or(bb_baltrit64_t a, bb_baltrit64_t b);\n\
         BB_EXPORT int32_t bb_baltrit_dot(bb_baltrit64_t a, bb_baltrit64_t b);\n\
         BB_EXPORT void bb_baltrit_and_raw(uint64_t ap, uint64_t an, uint64_t bp, uint64_t bn, uint64_t* out_p, uint64_t* out_n);\n\
         BB_EXPORT void bb_baltrit_or_raw(uint64_t ap, uint64_t an, uint64_t bp, uint64_t bn, uint64_t* out_p, uint64_t* out_n);\n\
         BB_EXPORT int32_t bb_baltrit_dot_raw(uint64_t ap, uint64_t an, uint64_t bp, uint64_t bn);\n\
         BB_EXPORT float bb_dot_f32(const float* a, const float* b, size_t n);\n\
         BB_EXPORT void bb_saxpy_f32(float alpha, const float* x, float* y, size_t n);\n\
         BB_EXPORT void bb_rmsnorm_f32(const float* src, const float* weight, float* dst, size_t n, float eps);\n\
         BB_EXPORT void bb_softmax_f32(const float* src, float* dst, size_t n);\n\
         BB_EXPORT void bb_act_transpose_i8_64(const int8_t* x, size_t cols, uint64_t* out_planes8);\n\
         BB_EXPORT void bb_baltrit_gemv_w158a8(const uint64_t* w_pos, const uint64_t* w_neg, size_t rows, size_t words_per_row, const int8_t* x, size_t cols, int32_t* out_rows);\n\
         BB_EXPORT uint64_t bb_goldilocks_mul(uint64_t a, uint64_t b);\n\
         BB_EXPORT uint64_t bb_poly4_snake_enc16(uint64_t pairs);\n\
         BB_EXPORT uint64_t bb_poly4_snake_dec16(uint64_t n);\n\
         BB_EXPORT void bb_xor_bytes(uint8_t* dst, const uint8_t* src, size_t len);\n",
    );
    if with_itsec {
        h.push_str(
            "\nBB_EXPORT void bb_secure_zeroize(void* ptr, size_t len);\n\
             BB_EXPORT int bb_ct_eq_bytes(const uint8_t* a, const uint8_t* b, size_t len);\n\
             BB_EXPORT uint8_t* bb_locked_alloc(size_t len, int* out_locked);\n\
             BB_EXPORT void bb_locked_free(uint8_t* ptr, size_t len, int locked);\n\
             BB_EXPORT void bb_sha256(const uint8_t* msg, size_t len, uint8_t out32[32]);\n\
             BB_EXPORT int bb_its_random_bytes(uint8_t* dst, size_t len);\n\
             BB_EXPORT void bb_gf128_mul_raw(uint64_t xh, uint64_t xl, uint64_t yh, uint64_t yl, uint64_t* oh, uint64_t* ol);\n\
             BB_EXPORT void bb_cw_gf128_mac(const uint8_t r_key[16], const uint8_t s_mask[16], const uint8_t* aad, size_t aad_len, const uint8_t* msg, size_t msg_len, uint8_t out_tag[16]);\n\
             BB_EXPORT int bb_cw_gf128_verify(const uint8_t r_key[16], const uint8_t s_mask[16], const uint8_t* aad, size_t aad_len, const uint8_t* msg, size_t msg_len, const uint8_t tag[16]);\n\
             BB_EXPORT int bb_shamir_split_gf256(const uint8_t* secret, size_t len, uint8_t k, uint8_t n, uint8_t* out_xs, uint8_t* out_shares, uint8_t* out_hashes32);\n\
             BB_EXPORT int bb_shamir_reconstruct_gf256(const uint8_t* xs, const uint8_t* shares, const uint8_t* hashes32, uint8_t k, uint8_t n, size_t len, uint8_t* out_secret);\n",
        );
    }
    h.push_str("\n#ifdef __cplusplus\n}\n#endif\n#endif /* BLOOD_BOOST_RT_H */\n");
    h
}

const C_CORE_BODY: &str = r##"/* blood_boost_rt.c — Zero-dependency C11 implementation exported by BloodBooster v1.3.0 */
#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
  #define _POSIX_C_SOURCE 200809L
#endif
#include "blood_boost_rt.h"
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(_M_X64) || defined(__x86_64__)
  #define BB_X86_64 1
  #if defined(_MSC_VER)
    #define BB_INLINE_AVX2_FMA static __forceinline
    #define BB_TARGET_AVX2_FMA __declspec(noinline)
    #define BB_TARGET_BMI2     __declspec(noinline)
    #define BB_TARGET_PCLMUL   __declspec(noinline)
    #define BB_INLINE_PCLMUL   static __forceinline
    #define BB_TARGET_RDSEED   __declspec(noinline)
    #define BB_TARGET_POPCNT   __declspec(noinline)
  #elif defined(__GNUC__) || defined(__clang__)
    #define BB_INLINE_AVX2_FMA __attribute__((always_inline, target("avx2,fma"))) static inline
    #define BB_TARGET_AVX2_FMA __attribute__((noinline, target("avx2,fma")))
    #define BB_TARGET_BMI2     __attribute__((noinline, target("bmi2")))
    #define BB_TARGET_PCLMUL   __attribute__((noinline, target("pclmul")))
    #define BB_INLINE_PCLMUL   __attribute__((always_inline, target("pclmul"))) static inline
    #define BB_TARGET_RDSEED   __attribute__((noinline, target("rdseed")))
    #define BB_TARGET_POPCNT   __attribute__((noinline, target("popcnt")))
  #endif
#endif

#if defined(_MSC_VER)
  #include <intrin.h>
  #pragma warning(disable: 4996)
#elif defined(BB_X86_64)
  #include <cpuid.h>
  #include <x86intrin.h>
#endif
#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <bcrypt.h>
  #if defined(_MSC_VER)
    #pragma comment(lib, "bcrypt.lib")
  #endif
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <unistd.h>
  #if defined(__APPLE__)
    #include <mach/mach_time.h>
  #else
    #include <time.h>
  #endif
#endif
#if defined(BB_X86_64)
  #include <immintrin.h>
#endif

#if defined(_MSC_VER)
static volatile long g_bb_caps_state = 0;
#else
static uint32_t g_bb_caps_state = 0u;
#endif

static uint32_t bb_query_cpuid_caps(void) {
#if defined(_MSC_VER)
    uint32_t cached = (uint32_t)_InterlockedCompareExchange(&g_bb_caps_state, 0, 0);
#else
    uint32_t cached = __atomic_load_n(&g_bb_caps_state, __ATOMIC_ACQUIRE);
#endif
    if (cached & 0x80000000u) return cached & 0x7FFFFFFFu;

    uint32_t caps = 0u;
#if defined(BB_X86_64)
  #if defined(_MSC_VER)
    int info1[4] = {0}, info7[4] = {0};
    __cpuid(info1, 1);
    int pclmul = (info1[2] >> 1) & 1;
    int fma = (info1[2] >> 12) & 1;
    int popcnt = (info1[2] >> 23) & 1;
    int osxsave = (info1[2] >> 27) & 1;
    if (pclmul) caps |= BB_CAP_PCLMULQDQ;
    if (popcnt) caps |= BB_CAP_POPCNT;
    if (osxsave && ((_xgetbv(0) & 6ull) == 6ull)) {
        __cpuidex(info7, 7, 0);
        if (((info7[1] >> 5) & 1) && fma) caps |= BB_CAP_AVX2_FMA;
        if ((info7[1] >> 8) & 1) caps |= BB_CAP_BMI2;
        if ((info7[1] >> 18) & 1) caps |= BB_CAP_RDSEED;
    }
  #else
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) caps |= BB_CAP_AVX2_FMA;
    if (__builtin_cpu_supports("bmi2")) caps |= BB_CAP_BMI2;
    if (__builtin_cpu_supports("pclmul")) caps |= BB_CAP_PCLMULQDQ;
    if (__builtin_cpu_supports("popcnt")) caps |= BB_CAP_POPCNT;
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d) && ((b >> 18) & 1u)) caps |= BB_CAP_RDSEED;
  #endif
#endif
#ifdef BB_WITH_ITSEC
    caps |= BB_CAP_ITSEC;
#endif
#if defined(_MSC_VER)
    (void)_InterlockedExchange(&g_bb_caps_state, (long)(caps | 0x80000000u));
#else
    __atomic_store_n(&g_bb_caps_state, caps | 0x80000000u, __ATOMIC_RELEASE);
#endif
    return caps;
}

uint32_t bb_rt_caps(void) { return bb_query_cpuid_caps(); }

#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
BB_INLINE_AVX2_FMA __m256 bb_avx2_ln_pos(__m256 x) {
    const __m256i xi = _mm256_castps_si256(x);
    const __m256i bias = _mm256_set1_epi32(127);
    const __m256i mant_mask = _mm256_set1_epi32(0x007FFFFF);
    const __m256i one_bits = _mm256_set1_epi32(0x3F800000);
    __m256 e_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(xi, 23), bias));
    __m256 m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(xi, mant_mask), one_bits));
    const __m256 cmp_hi = _mm256_cmp_ps(m, _mm256_set1_ps(1.41421356f), _CMP_GT_OQ);
    m = _mm256_blendv_ps(m, _mm256_mul_ps(m, _mm256_set1_ps(0.5f)), cmp_hi);
    e_f = _mm256_add_ps(e_f, _mm256_and_ps(cmp_hi, _mm256_set1_ps(1.0f)));
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 f = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    const __m256 t = _mm256_mul_ps(f, f);
    __m256 p = _mm256_fmadd_ps(t, _mm256_set1_ps(1.0f / 7.0f), _mm256_set1_ps(1.0f / 5.0f));
    p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(1.0f / 3.0f));
    p = _mm256_fmadd_ps(t, p, one);
    const __m256 ln_m = _mm256_mul_ps(_mm256_mul_ps(f, _mm256_set1_ps(2.0f)), p);
    return _mm256_fmadd_ps(e_f, _mm256_set1_ps(0.69314718f), ln_m);
}

BB_INLINE_AVX2_FMA __m256 bb_avx2_exp(__m256 x) {
    const __m256 vx = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-80.0f)), _mm256_set1_ps(80.0f));
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(vx, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.4286068e-6f), _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.69314575f), vx));
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0f / 120.0f), _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(r, p, one);
    const __m256 exp_r = _mm256_fmadd_ps(r, p, one);
    const __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127));
    const __m256 res = _mm256_mul_ps(exp_r, _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23)));
    return _mm256_blendv_ps(res, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

static BB_TARGET_AVX2_FMA size_t bb_fast_rsqrt_avx2(const float* src, float* dst, size_t n) {
    size_t i = 0u;
    const __m256 half = _mm256_set1_ps(0.5f), one_five = _mm256_set1_ps(1.5f);
    const __m256 zero = _mm256_setzero_ps(), pinf = _mm256_set1_ps(INFINITY);
    const __m256 fmin = _mm256_set1_ps(1.17549435e-38f);
    for (; i + 8u <= n; i += 8u) {
        __m256 x = _mm256_loadu_ps(src + i);
        __m256 pos = _mm256_cmp_ps(x, zero, _CMP_GT_OQ);
        /* Fallback for positive subnormals so rsqrt(1e-40f) returns finite ~1e20f, not -inf. */
        if (_mm256_movemask_ps(_mm256_and_ps(pos, _mm256_cmp_ps(x, fmin, _CMP_LT_OQ))) != 0) {
            for (size_t j = i; j < i + 8u; ++j) {
                float xv = src[j];
                dst[j] = (xv > 0.0f && isfinite(xv)) ? (1.0f / sqrtf(xv)) : 0.0f;
            }
            continue;
        }
        __m256 ok = _mm256_and_ps(pos, _mm256_cmp_ps(x, pinf, _CMP_LT_OQ));
        __m256 y0 = _mm256_rsqrt_ps(x);
        /* Avoid y0*y0 overflow/underflow for extreme magnitudes (e.g. 1e-37f or 1e38f). */
        __m256 nr = _mm256_fnmadd_ps(_mm256_mul_ps(x, y0), _mm256_mul_ps(y0, half), one_five);
        _mm256_storeu_ps(dst + i, _mm256_and_ps(_mm256_mul_ps(y0, nr), ok));
    }
    _mm256_zeroupper();
    return i;
}

static BB_TARGET_AVX2_FMA size_t bb_fast_asinh_avx2(const float* src, float* dst, size_t n) {
    size_t i = 0u;
    const __m256 sgn_m = _mm256_set1_ps(-0.0f);
    const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 one = _mm256_set1_ps(1.0f), big_t = _mm256_set1_ps(1e18f);
    const __m256 ln2 = _mm256_set1_ps(0.69314718f), pinf = _mm256_set1_ps(INFINITY);
    for (; i + 8u <= n; i += 8u) {
        __m256 vx = _mm256_loadu_ps(src + i);
        __m256 sgn = _mm256_and_ps(vx, sgn_m);
        __m256 ax = _mm256_and_ps(vx, abs_m);
        __m256 norm = bb_avx2_ln_pos(_mm256_add_ps(ax, _mm256_sqrt_ps(_mm256_fmadd_ps(ax, ax, one))));
        __m256 large = _mm256_add_ps(bb_avx2_ln_pos(ax), ln2);
        __m256 res = _mm256_or_ps(_mm256_blendv_ps(norm, large, _mm256_cmp_ps(ax, big_t, _CMP_GT_OQ)), sgn);
        _mm256_storeu_ps(dst + i, _mm256_blendv_ps(res, vx, _mm256_cmp_ps(ax, pinf, _CMP_NLT_UQ)));
    }
    _mm256_zeroupper();
    return i;
}

static BB_TARGET_AVX2_FMA size_t bb_fast_exp_avx2(const float* src, float* dst, size_t n) {
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, bb_avx2_exp(_mm256_loadu_ps(src + i)));
    }
    _mm256_zeroupper();
    return i;
}

static BB_TARGET_AVX2_FMA size_t bb_fast_sincos_avx2(const float* src, float* dst_sin, float* dst_cos, size_t n) {
    size_t i = 0u;
    const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 lim = _mm256_set1_ps(32768.0f);
    const __m256 inv_pio2 = _mm256_set1_ps(0.63661977f);
    const __m256 p1 = _mm256_set1_ps(1.5703125f), p2 = _mm256_set1_ps(4.8375129e-4f), p3 = _mm256_set1_ps(7.5497899e-8f);
    const __m256 one = _mm256_set1_ps(1.0f), s3 = _mm256_set1_ps(-1.6666657e-1f), s5 = _mm256_set1_ps(8.3321579e-3f), s7 = _mm256_set1_ps(-1.9515296e-4f);
    const __m256 c2 = _mm256_set1_ps(-0.5f), c4 = _mm256_set1_ps(4.1666645e-2f), c6 = _mm256_set1_ps(-1.3887316e-3f), c8 = _mm256_set1_ps(2.4433157e-5f);
    const __m256i sbit = _mm256_set1_epi32((int)0x80000000u);
    for (; i + 8u <= n; i += 8u) {
        __m256 x = _mm256_loadu_ps(src + i);
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(x, abs_m), lim, _CMP_NLT_UQ)) != 0) {
            for (size_t j = i; j < i + 8u; ++j) { float xv = src[j]; dst_sin[j] = sinf(xv); dst_cos[j] = cosf(xv); }
            continue;
        }
        __m256 qf = _mm256_round_ps(_mm256_mul_ps(x, inv_pio2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256i q = _mm256_cvtps_epi32(qf);
        __m256 r = _mm256_fnmadd_ps(qf, p3, _mm256_fnmadd_ps(qf, p2, _mm256_fnmadd_ps(qf, p1, x)));
        __m256 r2 = _mm256_mul_ps(r, r);
        __m256 sp = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(s7, r2, s5), r2, s3), _mm256_mul_ps(r2, r), r);
        __m256 cp = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(c8, r2, c6), r2, c4), r2, c2), r2, one);
        __m256 sw = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(q, _mm256_set1_epi32(1)), _mm256_set1_epi32(1)));
        __m256 sneg = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q, _mm256_set1_epi32(2)), 30));
        __m256 cneg = _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(_mm256_add_epi32(q, _mm256_set1_epi32(1)), 30), sbit));
        _mm256_storeu_ps(dst_sin + i, _mm256_xor_ps(_mm256_blendv_ps(sp, cp, sw), sneg));
        _mm256_storeu_ps(dst_cos + i, _mm256_xor_ps(_mm256_blendv_ps(cp, sp, sw), cneg));
    }
    _mm256_zeroupper();
    return i;
}

static BB_TARGET_AVX2_FMA size_t bb_fast_atan2_avx2(const float* ys, const float* xs, float* dst, size_t n) {
    size_t i = 0u;
    const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 sgn_m = _mm256_set1_ps(-0.0f), zero = _mm256_setzero_ps(), pinf = _mm256_set1_ps(INFINITY);
    const __m256 pi = _mm256_set1_ps(3.14159265f), pio2 = _mm256_set1_ps(1.57079633f);
    const __m256 p1 = _mm256_set1_ps(0.99997726f), p3 = _mm256_set1_ps(-0.33262347f), p5 = _mm256_set1_ps(0.19354346f);
    const __m256 p7 = _mm256_set1_ps(-0.11643287f), p9 = _mm256_set1_ps(0.05265332f), p11 = _mm256_set1_ps(-0.01172120f);
    for (; i + 8u <= n; i += 8u) {
        __m256 y = _mm256_loadu_ps(ys + i), x = _mm256_loadu_ps(xs + i);
        __m256 ay = _mm256_and_ps(y, abs_m), ax = _mm256_and_ps(x, abs_m);
        if (_mm256_movemask_ps(_mm256_or_ps(_mm256_cmp_ps(ay, pinf, _CMP_NLT_UQ), _mm256_cmp_ps(ax, pinf, _CMP_NLT_UQ))) != 0) {
            for (size_t j = i; j < i + 8u; ++j) dst[j] = atan2f(ys[j], xs[j]);
            continue;
        }
        __m256 sw = _mm256_cmp_ps(ay, ax, _CMP_GT_OQ);
        __m256 num = _mm256_blendv_ps(ay, ax, sw), draw = _mm256_blendv_ps(ax, ay, sw);
        __m256 den = _mm256_blendv_ps(draw, _mm256_set1_ps(1.0f), _mm256_cmp_ps(draw, zero, _CMP_EQ_OQ));
        __m256 t = _mm256_div_ps(num, den), t2 = _mm256_mul_ps(t, t);
        __m256 p = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(p11, t2, p9), t2, p7), t2, p5), t2, p3), t2, p1);
        __m256 a = _mm256_mul_ps(t, p);
        a = _mm256_blendv_ps(a, _mm256_sub_ps(pio2, a), sw);
        /* Inspect sign bit of x so atan2(+/-0.0f, -0.0f) returns IEEE-754 +/-pi. */
        __m256 x_neg = _mm256_castsi256_ps(_mm256_srai_epi32(_mm256_castps_si256(x), 31));
        a = _mm256_blendv_ps(a, _mm256_sub_ps(pi, a), x_neg);
        _mm256_storeu_ps(dst + i, _mm256_or_ps(a, _mm256_and_ps(y, sgn_m)));
    }
    _mm256_zeroupper();
    return i;
}

static BB_TARGET_AVX2_FMA size_t bb_fast_log2_avx2(const float* src, float* dst, size_t n) {
    size_t i = 0u;
    const __m256 l2e = _mm256_set1_ps(1.44269504f), min_x = _mm256_set1_ps(1e-30f);
    const __m256 pinf = _mm256_set1_ps(INFINITY);
    for (; i + 8u <= n; i += 8u) {
        __m256 raw = _mm256_loadu_ps(src + i);
        __m256 res = _mm256_mul_ps(bb_avx2_ln_pos(_mm256_max_ps(raw, min_x)), l2e);
        /* Preserve both +inf -> +inf and NaN -> NaN in a single unordered compare. */
        _mm256_storeu_ps(dst + i, _mm256_blendv_ps(res, raw, _mm256_cmp_ps(raw, pinf, _CMP_NLT_UQ)));
    }
    _mm256_zeroupper();
    return i;
}

static BB_TARGET_AVX2_FMA size_t bb_fast_tanh_avx2(const float* src, float* dst, size_t n) {
    size_t i = 0u;
    const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 sgn_m = _mm256_set1_ps(-0.0f), one = _mm256_set1_ps(1.0f);
    const __m256 ntwo = _mm256_set1_ps(-2.0f), lim = _mm256_set1_ps(9.0f);
    for (; i + 8u <= n; i += 8u) {
        __m256 x = _mm256_loadu_ps(src + i);
        __m256 e = bb_avx2_exp(_mm256_mul_ps(_mm256_min_ps(_mm256_and_ps(x, abs_m), lim), ntwo));
        __m256 t = _mm256_or_ps(_mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e)), _mm256_and_ps(x, sgn_m));
        _mm256_storeu_ps(dst + i, _mm256_blendv_ps(t, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q)));
    }
    _mm256_zeroupper();
    return i;
}
#endif

void bb_fast_rsqrt_f32(const float* src, float* dst, size_t n) {
    if (!src || !dst || n == 0u) return;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if (bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) i = bb_fast_rsqrt_avx2(src, dst, n);
#endif
    for (; i < n; ++i) {
        float x = src[i];
        dst[i] = (x > 0.0f && isfinite(x)) ? (1.0f / sqrtf(x)) : 0.0f;
    }
}

void bb_fast_asinh_f32(const float* src, float* dst, size_t n) {
    if (!src || !dst || n == 0u) return;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if (bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) i = bb_fast_asinh_avx2(src, dst, n);
#endif
    for (; i < n; ++i) dst[i] = asinhf(src[i]);
}

void bb_fast_exp_f32(const float* src, float* dst, size_t n) {
    if (!src || !dst || n == 0u) return;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if (bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) i = bb_fast_exp_avx2(src, dst, n);
#endif
    for (; i < n; ++i) {
        float x = src[i];
        if (isnan(x)) { dst[i] = x; continue; }
        if (x < -80.0f) x = -80.0f;
        if (x > 80.0f) x = 80.0f;
        dst[i] = expf(x);
    }
}

void bb_fast_sincos_f32(const float* src, float* dst_sin, float* dst_cos, size_t n) {
    if (!src || !dst_sin || !dst_cos || n == 0u) return;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if (bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) i = bb_fast_sincos_avx2(src, dst_sin, dst_cos, n);
#endif
    for (; i < n; ++i) { float xv = src[i]; dst_sin[i] = sinf(xv); dst_cos[i] = cosf(xv); }
}

void bb_fast_atan2_f32(const float* ys, const float* xs, float* dst, size_t n) {
    if (!ys || !xs || !dst || n == 0u) return;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if (bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) i = bb_fast_atan2_avx2(ys, xs, dst, n);
#endif
    for (; i < n; ++i) dst[i] = atan2f(ys[i], xs[i]);
}

void bb_fast_log2_f32(const float* src, float* dst, size_t n) {
    if (!src || !dst || n == 0u) return;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if (bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) i = bb_fast_log2_avx2(src, dst, n);
#endif
    for (; i < n; ++i) {
        float x = src[i];
        if (isnan(x) || (isinf(x) && x > 0.0f)) { dst[i] = x; continue; }
        dst[i] = log2f(x > 1e-30f ? x : 1e-30f);
    }
}

void bb_fast_tanh_f32(const float* src, float* dst, size_t n) {
    if (!src || !dst || n == 0u) return;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if (bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) i = bb_fast_tanh_avx2(src, dst, n);
#endif
    for (; i < n; ++i) dst[i] = tanhf(src[i]);
}

static void bb_two_sum(double a, double b, double* s, double* e) {
    double sum = a + b, v = sum - a;
    *s = sum; *e = (a - (sum - v)) + (b - v);
}

static void bb_two_prod(double a, double b, double* p, double* e) {
    double prod = a * b;
    *p = prod; *e = fma(a, b, -prod);
}

#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
BB_INLINE_AVX2_FMA float bb_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    __m128 s2 = _mm_add_ps(s, sh);
    return _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(sh, s2)));
}

BB_INLINE_AVX2_FMA float bb_hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(m);
    __m128 m2 = _mm_max_ps(m, sh);
    return _mm_cvtss_f32(_mm_max_ss(m2, _mm_movehl_ps(sh, m2)));
}

static BB_TARGET_AVX2_FMA size_t bb_sum2_f64_avx2(const double* xs, size_t n, double out_s[4], double out_c[4]) {
    size_t i = 0u;
    __m256d s = _mm256_setzero_pd(), c = _mm256_setzero_pd();
    for (; i + 4u <= n; i += 4u) {
        __m256d x = _mm256_loadu_pd(xs + i);
        __m256d sum = _mm256_add_pd(s, x);
        __m256d v = _mm256_sub_pd(sum, s);
        __m256d e = _mm256_add_pd(_mm256_sub_pd(s, _mm256_sub_pd(sum, v)), _mm256_sub_pd(x, v));
        s = sum; c = _mm256_add_pd(c, e);
    }
    _mm256_storeu_pd(out_s, s);
    _mm256_storeu_pd(out_c, c);
    _mm256_zeroupper();
    return i;
}

static BB_TARGET_AVX2_FMA size_t bb_dot2_f64_avx2(const double* a, const double* b, size_t n, double out_s[4], double out_c[4]) {
    size_t i = 0u;
    __m256d s = _mm256_setzero_pd(), c = _mm256_setzero_pd();
    for (; i + 4u <= n; i += 4u) {
        __m256d va = _mm256_loadu_pd(a + i), vb = _mm256_loadu_pd(b + i);
        __m256d p = _mm256_mul_pd(va, vb);
        __m256d ep = _mm256_fmsub_pd(va, vb, p);
        __m256d sum = _mm256_add_pd(s, p);
        __m256d v = _mm256_sub_pd(sum, s);
        __m256d es = _mm256_add_pd(_mm256_sub_pd(s, _mm256_sub_pd(sum, v)), _mm256_sub_pd(p, v));
        s = sum; c = _mm256_add_pd(c, _mm256_add_pd(es, ep));
    }
    _mm256_storeu_pd(out_s, s);
    _mm256_storeu_pd(out_c, c);
    _mm256_zeroupper();
    return i;
}

static BB_TARGET_AVX2_FMA float bb_dot_f32_avx2(const float* a, const float* b, size_t n, size_t* out_i) {
    size_t i = 0u;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
    }
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float res = bb_hsum256_ps(_mm256_add_ps(acc0, acc1));
    _mm256_zeroupper();
    *out_i = i;
    return res;
}

static BB_TARGET_AVX2_FMA size_t bb_saxpy_f32_avx2(float alpha, const float* x, float* y, size_t n) {
    size_t i = 0u;
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 16u <= n; i += 16u) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
        _mm256_storeu_ps(y + i + 8u, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i + 8u), _mm256_loadu_ps(y + i + 8u)));
    }
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    _mm256_zeroupper();
    return i;
}

static BB_TARGET_AVX2_FMA size_t bb_rmsnorm_scale_avx2(const float* src, const float* weight, float* dst, size_t n, float inv_rms) {
    size_t i = 0u;
    __m256 vi = _mm256_set1_ps(inv_rms);
    if (weight) {
        for (; i + 8u <= n; i += 8u) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + i), vi);
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(v, _mm256_loadu_ps(weight + i)));
        }
    } else {
        for (; i + 8u <= n; i += 8u) {
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), vi));
        }
    }
    _mm256_zeroupper();
    return i;
}

static BB_TARGET_AVX2_FMA void bb_softmax_avx2(const float* src, float* dst, size_t n) {
    size_t i = 0u;
    __m256 vmax = _mm256_loadu_ps(src);
    for (i = 8u; i + 8u <= n; i += 8u) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(src + i));
    float max_v = bb_hmax256_ps(vmax);
    for (; i < n; ++i) if (src[i] > max_v) max_v = src[i];
    __m256 vm = _mm256_set1_ps(max_v), vsum = _mm256_setzero_ps();
    for (i = 0u; i + 8u <= n; i += 8u) {
        __m256 e = bb_avx2_exp(_mm256_sub_ps(_mm256_loadu_ps(src + i), vm));
        _mm256_storeu_ps(dst + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    float sum = bb_hsum256_ps(vsum);
    for (; i < n; ++i) { float e = expf(src[i] - max_v); dst[i] = e; sum += e; }
    float inv_s = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
    __m256 vi = _mm256_set1_ps(inv_s);
    for (i = 0u; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vi));
    }
    _mm256_zeroupper();
    for (; i < n; ++i) dst[i] *= inv_s;
}

static BB_TARGET_AVX2_FMA size_t bb_act_transpose_i8_64_avx2(const int8_t* x, size_t cols, uint64_t* out_planes8) {
    size_t w = 0u, nwords = cols / 64u;
    for (; w < nwords; ++w) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(x + w * 64u));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(x + w * 64u + 32u));
        uint64_t* dst = out_planes8 + w * 8u;
        for (int b = 7; b >= 0; --b) {
            uint32_t m0 = (uint32_t)_mm256_movemask_epi8(v0);
            uint32_t m1 = (uint32_t)_mm256_movemask_epi8(v1);
            dst[b] = (uint64_t)m0 | ((uint64_t)m1 << 32);
            v0 = _mm256_add_epi8(v0, v0);
            v1 = _mm256_add_epi8(v1, v1);
        }
    }
    _mm256_zeroupper();
    return nwords;
}

static BB_TARGET_AVX2_FMA size_t bb_xor_bytes_avx2(uint8_t* dst, const uint8_t* src, size_t len) {
    size_t i = 0u;
    for (; i + 32u <= len; i += 32u) {
        __m256i d = _mm256_loadu_si256((const __m256i*)(dst + i));
        __m256i s = _mm256_loadu_si256((const __m256i*)(src + i));
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_xor_si256(d, s));
    }
    _mm256_zeroupper();
    return i;
}
#endif

double bb_sum2_f64(const double* xs, size_t n) {
    if (!xs || n == 0u) return 0.0;
    double s = 0.0, c = 0.0;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if ((bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) && n >= 4u) {
        double sv[4], cv[4];
        i = bb_sum2_f64_avx2(xs, n, sv, cv);
        for (int k = 0; k < 4; ++k) { double ns, e; bb_two_sum(s, sv[k], &ns, &e); s = ns; c += e + cv[k]; }
    }
#endif
    for (; i < n; ++i) { double ns, e; bb_two_sum(s, xs[i], &ns, &e); s = ns; c += e; }
    return s + c;
}

double bb_dot2_f64(const double* a, const double* b, size_t n) {
    if (!a || !b || n == 0u) return 0.0;
    double s = 0.0, c = 0.0;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if ((bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) && n >= 4u) {
        double sv[4], cv[4];
        i = bb_dot2_f64_avx2(a, b, n, sv, cv);
        for (int k = 0; k < 4; ++k) { double ns, e; bb_two_sum(s, sv[k], &ns, &e); s = ns; c += e + cv[k]; }
    }
#endif
    for (; i < n; ++i) {
        double p, ep, ns, es;
        bb_two_prod(a[i], b[i], &p, &ep);
        bb_two_sum(s, p, &ns, &es);
        s = ns; c += es + ep;
    }
    return s + c;
}

float bb_dot_f32(const float* a, const float* b, size_t n) {
    if (!a || !b || n == 0u) return 0.0f;
    size_t i = 0u;
    float acc = 0.0f;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if ((bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) && n >= 8u) acc = bb_dot_f32_avx2(a, b, n, &i);
#endif
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

void bb_saxpy_f32(float alpha, const float* x, float* y, size_t n) {
    if (!x || !y || n == 0u) return;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if ((bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) && n >= 8u) i = bb_saxpy_f32_avx2(alpha, x, y, n);
#endif
    for (; i < n; ++i) y[i] += alpha * x[i];
}

void bb_rmsnorm_f32(const float* src, const float* weight, float* dst, size_t n, float eps) {
    if (!src || !dst || n == 0u) return;
    float sum_sq = bb_dot_f32(src, src, n);
    float e = (eps > 0.0f) ? eps : 1e-6f;
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)n + e);
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if ((bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) && n >= 8u) {
        i = bb_rmsnorm_scale_avx2(src, weight, dst, n, inv_rms);
    }
#endif
    if (weight) {
        for (; i < n; ++i) dst[i] = src[i] * inv_rms * weight[i];
    } else {
        for (; i < n; ++i) dst[i] = src[i] * inv_rms;
    }
}

void bb_softmax_f32(const float* src, float* dst, size_t n) {
    if (!src || !dst || n == 0u) return;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if ((bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) && n >= 8u) { bb_softmax_avx2(src, dst, n); return; }
#endif
    float max_v = src[0];
    for (size_t i = 1u; i < n; ++i) if (src[i] > max_v) max_v = src[i];
    float sum = 0.0f;
    for (size_t i = 0u; i < n; ++i) { float e = expf(src[i] - max_v); dst[i] = e; sum += e; }
    float inv_s = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
    for (size_t i = 0u; i < n; ++i) dst[i] *= inv_s;
}

void bb_xor_bytes(uint8_t* dst, const uint8_t* src, size_t len) {
    if (!dst || !src || len == 0u) return;
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if ((bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) && len >= 32u) i = bb_xor_bytes_avx2(dst, src, len);
#endif
    for (; i + 8u <= len; i += 8u) {
        uint64_t a, b; memcpy(&a, dst + i, 8u); memcpy(&b, src + i, 8u);
        a ^= b; memcpy(dst + i, &a, 8u);
    }
    for (; i < len; ++i) dst[i] ^= src[i];
}

uint64_t bb_fastmod_u32_inv(uint32_t divisor) {
    uint32_t d = (divisor == 0u) ? 1u : divisor;
    return (d <= 1u) ? 0ull : ((UINT64_MAX / (uint64_t)d) + 1ull);
}

uint32_t bb_fastmod_u32_rem_raw(uint32_t divisor, uint64_t inv_m, uint32_t n) {
    uint32_t d = (divisor == 0u) ? 1u : divisor;
    if (d <= 1u) return 0u;
    uint64_t low = inv_m * (uint64_t)n;
#if defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    (void)_umul128(low, (uint64_t)d, &hi);
    return (uint32_t)hi;
#elif defined(__SIZEOF_INT128__)
    return (uint32_t)((((unsigned __int128)low) * (unsigned __int128)d) >> 64);
#else
    return n % d;
#endif
}

bb_fastmod_u32_t bb_fastmod_u32_init(uint32_t divisor) {
    uint32_t d = (divisor == 0u) ? 1u : divisor;
    bb_fastmod_u32_t fm = { d, bb_fastmod_u32_inv(d) };
    return fm;
}

uint32_t bb_fastmod_u32_rem(bb_fastmod_u32_t fm, uint32_t n) {
    return bb_fastmod_u32_rem_raw(fm.divisor, fm.inv_m, n);
}

int bb_fastmod_u32_divisible(bb_fastmod_u32_t fm, uint32_t n) {
    return bb_fastmod_u32_rem(fm, n) == 0u ? 1 : 0;
}

static uint64_t bb_part1by1(uint64_t x) {
    x &= 0x00000000FFFFFFFFull;
    x = (x | (x << 16)) & 0x0000FFFF0000FFFFull;
    x = (x | (x << 8))  & 0x00FF00FF00FF00FFull;
    x = (x | (x << 4))  & 0x0F0F0F0F0F0F0F0Full;
    x = (x | (x << 2))  & 0x3333333333333333ull;
    return (x | (x << 1)) & 0x5555555555555555ull;
}

static uint64_t bb_compact1by1(uint64_t x) {
    x &= 0x5555555555555555ull;
    x = (x | (x >> 1))  & 0x3333333333333333ull;
    x = (x | (x >> 2))  & 0x0F0F0F0F0F0F0F0Full;
    x = (x | (x >> 4))  & 0x00FF00FF00FF00FFull;
    x = (x | (x >> 8))  & 0x0000FFFF0000FFFFull;
    return (x | (x >> 16)) & 0x00000000FFFFFFFFull;
}

#if defined(BB_X86_64) && defined(BB_TARGET_BMI2)
static BB_TARGET_BMI2 uint64_t bb_morton_encode_bmi2(uint32_t x, uint32_t y) {
    return _pdep_u64((uint64_t)x, 0x5555555555555555ull) | _pdep_u64((uint64_t)y, 0xAAAAAAAAAAAAAAAAull);
}

static BB_TARGET_BMI2 void bb_morton_decode_bmi2(uint64_t z, uint32_t* out_x, uint32_t* out_y) {
    if (out_x) *out_x = (uint32_t)_pext_u64(z, 0x5555555555555555ull);
    if (out_y) *out_y = (uint32_t)_pext_u64(z, 0xAAAAAAAAAAAAAAAAull);
}
#endif

uint64_t bb_morton_encode_64(uint32_t x, uint32_t y) {
#if defined(BB_X86_64) && defined(BB_TARGET_BMI2)
    if (bb_query_cpuid_caps() & BB_CAP_BMI2) return bb_morton_encode_bmi2(x, y);
#endif
    return bb_part1by1((uint64_t)x) | (bb_part1by1((uint64_t)y) << 1);
}

void bb_morton_decode_64(uint64_t z, uint32_t* out_x, uint32_t* out_y) {
#if defined(BB_X86_64) && defined(BB_TARGET_BMI2)
    if (bb_query_cpuid_caps() & BB_CAP_BMI2) { bb_morton_decode_bmi2(z, out_x, out_y); return; }
#endif
    if (out_x) *out_x = (uint32_t)bb_compact1by1(z);
    if (out_y) *out_y = (uint32_t)bb_compact1by1(z >> 1);
}

bb_baltrit64_t bb_baltrit_and(bb_baltrit64_t a, bb_baltrit64_t b) {
    bb_baltrit64_t r = { a.pos & b.pos, a.neg | b.neg }; return r;
}

bb_baltrit64_t bb_baltrit_or(bb_baltrit64_t a, bb_baltrit64_t b) {
    bb_baltrit64_t r = { a.pos | b.pos, a.neg & b.neg }; return r;
}

void bb_baltrit_and_raw(uint64_t ap, uint64_t an, uint64_t bp, uint64_t bn, uint64_t* out_p, uint64_t* out_n) {
    if (out_p) *out_p = ap & bp;
    if (out_n) *out_n = an | bn;
}

void bb_baltrit_or_raw(uint64_t ap, uint64_t an, uint64_t bp, uint64_t bn, uint64_t* out_p, uint64_t* out_n) {
    if (out_p) *out_p = ap | bp;
    if (out_n) *out_n = an & bn;
}

static int32_t bb_popcnt64_swar(uint64_t v) {
    v = v - ((v >> 1) & 0x5555555555555555ull);
    v = (v & 0x3333333333333333ull) + ((v >> 2) & 0x3333333333333333ull);
    v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    return (int32_t)((v * 0x0101010101010101ull) >> 56);
}

#if defined(BB_X86_64) && defined(BB_TARGET_POPCNT)
static BB_TARGET_POPCNT int32_t bb_popcnt64_hw(uint64_t v) {
  #if defined(_MSC_VER)
    return (int32_t)__popcnt64(v);
  #else
    return __builtin_popcountll(v);
  #endif
}
#endif

int32_t bb_baltrit_dot_raw(uint64_t ap, uint64_t an, uint64_t bp, uint64_t bn) {
    uint64_t same = (ap & bp) | (an & bn);
    uint64_t opp  = (ap & bn) | (an & bp);
#if defined(BB_X86_64) && defined(BB_TARGET_POPCNT)
    if (bb_query_cpuid_caps() & BB_CAP_POPCNT) {
        return bb_popcnt64_hw(same) - bb_popcnt64_hw(opp);
    }
#endif
    return bb_popcnt64_swar(same) - bb_popcnt64_swar(opp);
}

int32_t bb_baltrit_dot(bb_baltrit64_t a, bb_baltrit64_t b) {
    return bb_baltrit_dot_raw(a.pos, a.neg, b.pos, b.neg);
}

void bb_act_transpose_i8_64(const int8_t* x, size_t cols, uint64_t* out_planes8) {
    if (!x || !out_planes8 || cols == 0u) return;
    size_t w = 0u, full_words = cols / 64u, total_words = (cols + 63u) / 64u;
#if defined(BB_X86_64) && defined(BB_INLINE_AVX2_FMA) && defined(BB_TARGET_AVX2_FMA)
    if ((bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) && full_words > 0u) {
        w = bb_act_transpose_i8_64_avx2(x, cols, out_planes8);
    }
#else
    (void)full_words;
#endif
    for (; w < total_words; ++w) {
        uint64_t p[8] = {0};
        size_t s = w * 64u, e = (s + 64u < cols) ? (s + 64u) : cols;
        for (size_t k = s; k < e; ++k) {
            uint8_t u = (uint8_t)x[k];
            uint64_t bit = 1ull << (k - s);
            for (int b = 0; b < 8; ++b) if ((u >> b) & 1u) p[b] |= bit;
        }
        memcpy(out_planes8 + w * 8u, p, sizeof(p));
    }
}

#if defined(BB_X86_64) && defined(BB_TARGET_POPCNT)
static BB_TARGET_POPCNT int32_t bb_baltrit_planes_dot_hw(uint64_t wp, uint64_t wn, const uint64_t p[8]) {
    uint32_t acc = 0u;
    for (int k = 0; k < 7; ++k) {
        int32_t dk = bb_popcnt64_hw(wp & p[k]) - bb_popcnt64_hw(wn & p[k]);
        acc += (uint32_t)dk << k;
    }
    int32_t d7 = bb_popcnt64_hw(wp & p[7]) - bb_popcnt64_hw(wn & p[7]);
    acc -= (uint32_t)d7 << 7;
    return (int32_t)acc;
}

static BB_TARGET_POPCNT void bb_baltrit_gemv_popcnt(const uint64_t* wp, const uint64_t* wn, size_t rows, size_t wpr, const uint64_t* planes, size_t nw, int32_t* out) {
    size_t r = 0u;
    for (; r + 4u <= rows; r += 4u) {
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const size_t b0 = r * wpr, b1 = b0 + wpr, b2 = b1 + wpr, b3 = b2 + wpr;
        for (size_t j = 0u; j < nw; ++j) {
            const uint64_t* pj = planes + j * 8u;
            s0 += bb_baltrit_planes_dot_hw(wp[b0 + j], wn[b0 + j], pj);
            s1 += bb_baltrit_planes_dot_hw(wp[b1 + j], wn[b1 + j], pj);
            s2 += bb_baltrit_planes_dot_hw(wp[b2 + j], wn[b2 + j], pj);
            s3 += bb_baltrit_planes_dot_hw(wp[b3 + j], wn[b3 + j], pj);
        }
        out[r] = s0; out[r + 1u] = s1; out[r + 2u] = s2; out[r + 3u] = s3;
    }
    for (; r < rows; ++r) {
        int32_t s = 0; const size_t br = r * wpr;
        for (size_t j = 0u; j < nw; ++j) s += bb_baltrit_planes_dot_hw(wp[br + j], wn[br + j], planes + j * 8u);
        out[r] = s;
    }
}
#endif

static int32_t bb_baltrit_planes_dot_swar(uint64_t wp, uint64_t wn, const uint64_t p[8]) {
    uint32_t acc = 0u;
    for (int k = 0; k < 7; ++k) {
        int32_t dk = bb_popcnt64_swar(wp & p[k]) - bb_popcnt64_swar(wn & p[k]);
        acc += (uint32_t)dk << k;
    }
    int32_t d7 = bb_popcnt64_swar(wp & p[7]) - bb_popcnt64_swar(wn & p[7]);
    acc -= (uint32_t)d7 << 7;
    return (int32_t)acc;
}

void bb_baltrit_gemv_w158a8(const uint64_t* w_pos, const uint64_t* w_neg, size_t rows, size_t words_per_row, const int8_t* x, size_t cols, int32_t* out_rows) {
    if (!w_pos || !w_neg || !x || !out_rows || rows == 0u || words_per_row == 0u || cols == 0u) return;
    if (words_per_row > SIZE_MAX / (8u * sizeof(uint64_t))) return;
    size_t max_cols = words_per_row <= (SIZE_MAX / 64u) ? (words_per_row * 64u) : SIZE_MAX;
    size_t eff_cols = (cols < max_cols) ? cols : max_cols;
    size_t nw = (eff_cols + 63u) / 64u;
    uint64_t stack_planes[512];
    uint64_t* planes = (nw <= 64u) ? stack_planes : (uint64_t*)malloc(nw * 8u * sizeof(uint64_t));
    if (!planes) return;
    bb_act_transpose_i8_64(x, eff_cols, planes);
#if defined(BB_X86_64) && defined(BB_TARGET_POPCNT)
    if (bb_query_cpuid_caps() & BB_CAP_POPCNT) {
        bb_baltrit_gemv_popcnt(w_pos, w_neg, rows, words_per_row, planes, nw, out_rows);
        if (planes != stack_planes) free(planes);
        return;
    }
#endif
    for (size_t r = 0u; r < rows; ++r) {
        int32_t s = 0; const size_t br = r * words_per_row;
        for (size_t j = 0u; j < nw; ++j) s += bb_baltrit_planes_dot_swar(w_pos[br + j], w_neg[br + j], planes + j * 8u);
        out_rows[r] = s;
    }
    if (planes != stack_planes) free(planes);
}

uint64_t bb_goldilocks_mul(uint64_t a, uint64_t b) {
    const uint64_t P = 0xFFFFFFFF00000001ull;
    const uint64_t EPS = 0xFFFFFFFFull;
    uint64_t x_lo = 0ull, x_hi = 0ull;
#if defined(_MSC_VER) && defined(_M_X64)
    x_lo = _umul128(a, b, &x_hi);
#elif defined(__SIZEOF_INT128__)
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    x_lo = (uint64_t)prod; x_hi = (uint64_t)(prod >> 64);
#else
    uint64_t a0 = a & EPS, a1 = a >> 32, b0 = b & EPS, b1 = b >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & EPS) + (p10 & EPS);
    x_lo = (p00 & EPS) | (mid << 32);
    x_hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
    uint64_t x_hi_hi = x_hi >> 32, x_hi_lo = x_hi & EPS;
    uint64_t t0 = x_lo - x_hi_hi;
    if (x_lo < x_hi_hi) t0 -= EPS;
    uint64_t t1 = x_hi_lo * EPS;
    uint64_t res = t0 + t1;
    if (res < t0) res += EPS;
    return (res >= P) ? (res - P) : res;
}

uint64_t bb_poly4_snake_enc16(uint64_t pairs) {
    const uint64_t M0 = 0x1111111111111111ull, M2 = 0x4444444444444444ull, LO2 = 0x3333333333333333ull;
    uint64_t a = (pairs >> 2) & LO2, b = pairs & LO2;
    uint64_t ge = (((a | M2) - b) >> 2) & M0;
    uint64_t ge_m2 = ge | (ge << 1);
    uint64_t k = b ^ ((a ^ b) & ge_m2);
    uint64_t k0 = k & M0, k1 = (k >> 1) & M0;
    uint64_t diff = (a ^ b) & (k0 | (k0 << 1));
    uint64_t ca = a ^ diff, cb = b ^ diff;
    uint64_t k2_plus_k = ((k1 & k0) << 3) | (k1 << 2) | ((k1 ^ k0) << 1);
    return (k2_plus_k + ca) - cb;
}

uint64_t bb_poly4_snake_dec16(uint64_t n) {
    const uint64_t M0 = 0x1111111111111111ull;
    uint64_t n0 = n & M0, n1 = (n >> 1) & M0, n2 = (n >> 2) & M0, n3 = (n >> 3) & M0;
    uint64_t nn0 = n0 ^ M0, nn1 = n1 ^ M0, nn2 = n2 ^ M0, nn3 = n3 ^ M0;
    uint64_t n1_xor_n0 = n1 ^ n0, n1_or_n0 = n1 | n0, n3_xor_n2 = n3 ^ n2, eq32 = n3_xor_n2 ^ M0;
    uint64_t a1 = (n2 & (n3 | n1)) | (n3 & (n1_xor_n0 ^ M0));
    uint64_t a0 = (eq32 & (n3 | n1)) | (n3_xor_n2 & ((n3 ^ n1) ^ M0) & (n3 ^ n0));
    uint64_t b1 = (n2 & nn1) | (nn3 & n2 & nn0) | (n3 & nn2 & n1_or_n0);
    uint64_t b0 = (nn3 & nn2 & n1_xor_n0) | (nn3 & n2 & (n1 & n0)) | (n3 & nn2 & n1_or_n0) | (n3 & n2 & nn0);
    uint64_t k0 = (n3 & (n2 | n1_or_n0)) | (nn3 & nn2 & n1_or_n0);
    uint64_t d1 = (a1 ^ b1) & k0, d0 = (a0 ^ b0) & k0;
    return ((a1 ^ d1) << 3) | ((a0 ^ d0) << 2) | ((b1 ^ d1) << 1) | (b0 ^ d0);
}
"##;

const C_ITSEC_BODY: &str = r##"
#ifdef BB_WITH_ITSEC
void bb_secure_zeroize(void* ptr, size_t len) {
    if (!ptr || len == 0u) return;
    volatile uint8_t* p = (volatile uint8_t*)ptr;
    for (size_t i = 0u; i < len; ++i) p[i] = 0u;
#if defined(_MSC_VER)
    _ReadWriteBarrier();
#else
    __asm__ __volatile__("" : : "r"(ptr) : "memory");
#endif
}

int bb_ct_eq_bytes(const uint8_t* a, const uint8_t* b, size_t len) {
    if (len == 0u) return 1;
    if (!a || !b) return 0;
    volatile uint8_t diff = 0u;
    for (size_t i = 0u; i < len; ++i) diff = (uint8_t)(diff | (uint8_t)(a[i] ^ b[i]));
    return diff == 0u ? 1 : 0;
}

uint8_t* bb_locked_alloc(size_t len, int* out_locked) {
    int locked = 0;
    if (len == 0u) { if (out_locked) *out_locked = 1; return NULL; }
    uint8_t* p = (uint8_t*)calloc(1, len);
    if (!p) { if (out_locked) *out_locked = 0; return NULL; }
#if defined(_WIN32)
    locked = (VirtualLock(p, len) != 0) ? 1 : 0;
#else
    locked = (mlock(p, len) == 0) ? 1 : 0;
#endif
    if (out_locked) *out_locked = locked;
    return p;
}

void bb_locked_free(uint8_t* ptr, size_t len, int locked) {
    if (!ptr) return;
    bb_secure_zeroize(ptr, len);
    if (locked && len > 0u) {
#if defined(_WIN32)
        (void)VirtualUnlock(ptr, len);
#else
        (void)munlock(ptr, len);
#endif
    }
    free(ptr);
}

static uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void bb_sha256_compress(uint32_t h[8], const uint8_t c[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = ((uint32_t)c[i*4] << 24) | ((uint32_t)c[i*4+1] << 16) | ((uint32_t)c[i*4+2] << 8) | (uint32_t)c[i*4+3];
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=h[0], b=h[1], cc=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t t1 = hh + s1 + ((e & f) ^ ((~e) & g)) + K[i] + w[i];
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t t2 = s0 + ((a & b) ^ (a & cc) ^ (b & cc));
        hh = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    h[0]+=a; h[1]+=b; h[2]+=cc; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    bb_secure_zeroize(w, sizeof(w));
}

typedef struct { uint32_t h[8]; uint8_t blk[64]; size_t blen; uint64_t total; } bb_sha256_ctx_t;

static void bb_sha256_init(bb_sha256_ctx_t* ctx) {
    ctx->h[0]=0x6a09e667u; ctx->h[1]=0xbb67ae85u; ctx->h[2]=0x3c6ef372u; ctx->h[3]=0xa54ff53au;
    ctx->h[4]=0x510e527fu; ctx->h[5]=0x9b05688cu; ctx->h[6]=0x1f83d9abu; ctx->h[7]=0x5be0cd19u;
    ctx->blen = 0u; ctx->total = 0u;
}

static void bb_sha256_update(bb_sha256_ctx_t* ctx, const uint8_t* data, size_t len) {
    ctx->total += (uint64_t)len;
    while (len > 0u) {
        size_t take = 64u - ctx->blen;
        if (take > len) take = len;
        memcpy(ctx->blk + ctx->blen, data, take);
        ctx->blen += take; data += take; len -= take;
        if (ctx->blen == 64u) { bb_sha256_compress(ctx->h, ctx->blk); ctx->blen = 0u; }
    }
}

static void bb_sha256_final(bb_sha256_ctx_t* ctx, uint8_t out32[32]) {
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    memcpy(tail, ctx->blk, ctx->blen);
    tail[ctx->blen] = 0x80u;
    size_t pad_len = (ctx->blen + 1u <= 56u) ? 64u : 128u;
    uint64_t bits = ctx->total * 8ull;
    for (int i = 0; i < 8; ++i) tail[pad_len - 1u - (size_t)i] = (uint8_t)(bits >> (i * 8));
    bb_sha256_compress(ctx->h, tail);
    if (pad_len == 128u) bb_sha256_compress(ctx->h, tail + 64);
    for (int i = 0; i < 8; ++i) {
        out32[i*4]   = (uint8_t)(ctx->h[i] >> 24);
        out32[i*4+1] = (uint8_t)(ctx->h[i] >> 16);
        out32[i*4+2] = (uint8_t)(ctx->h[i] >> 8);
        out32[i*4+3] = (uint8_t)(ctx->h[i]);
    }
    bb_secure_zeroize(tail, sizeof(tail));
    bb_secure_zeroize(ctx, sizeof(*ctx));
}

void bb_sha256(const uint8_t* msg, size_t len, uint8_t out32[32]) {
    if (!out32) return;
    bb_sha256_ctx_t ctx;
    bb_sha256_init(&ctx);
    if (msg && len > 0u) bb_sha256_update(&ctx, msg, len);
    bb_sha256_final(&ctx, out32);
}

static int bb_fill_os_rng(uint8_t* dst, size_t len) {
#if defined(_WIN32)
    if (len > 0x7FFFFFFFull) return 0;
    return BCryptGenRandom(NULL, dst, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0 ? 1 : 0;
#else
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return 0;
    size_t got = 0u;
    while (got < len) {
        ssize_t r = read(fd, dst + got, len - got);
        if (r <= 0) { close(fd); return 0; }
        got += (size_t)r;
    }
    close(fd); return 1;
#endif
}

#if defined(BB_X86_64) && defined(BB_TARGET_RDSEED)
static BB_TARGET_RDSEED uint64_t bb_read_rdseed64(void) {
    unsigned long long rs = 0ull;
    for (int r = 0; r < 8; ++r) {
        if (_rdseed64_step(&rs)) return (uint64_t)rs;
    }
    return 0ull;
}
#endif

static uint64_t bb_monotonic_entropy_word(void) {
#if defined(_WIN32)
    LARGE_INTEGER li;
    li.QuadPart = 0;
    (void)QueryPerformanceCounter(&li);
    return (uint64_t)li.QuadPart;
#elif defined(__APPLE__)
    return (uint64_t)mach_absolute_time();
#else
    struct timespec ts;
    ts.tv_sec = 0; ts.tv_nsec = 0;
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    return ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec;
#endif
}

int bb_its_random_bytes(uint8_t* dst, size_t len) {
    if (len == 0u) return 1;
    if (!dst || len > (SIZE_MAX / 2u) - 64u) return 0;
    size_t chunks = (len + 31u) / 32u;
    int l1 = 0, l2 = 0;
    uint8_t* raw = bb_locked_alloc(chunks * 64u, &l1);
    uint8_t* hw = bb_locked_alloc(chunks * 64u, &l2);
    if (!raw || !hw || !bb_fill_os_rng(raw, chunks * 64u)) {
        bb_locked_free(raw, chunks * 64u, l1);
        bb_locked_free(hw, chunks * 64u, l2);
        return 0;
    }
    const int has_rdseed = (bb_query_cpuid_caps() & BB_CAP_RDSEED) ? 1 : 0;
    for (size_t i = 0u; i < chunks * 8u; ++i) {
        uint64_t w = (uint64_t)i * 0x9E3779B97F4A7C15ull;
#if defined(BB_X86_64)
        w ^= __rdtsc();
  #if defined(BB_TARGET_RDSEED)
        if (has_rdseed) w ^= bb_read_rdseed64();
  #else
        (void)has_rdseed;
  #endif
#else
        (void)has_rdseed;
        w ^= bb_monotonic_entropy_word();
#endif
        memcpy(hw + i * 8u, &w, 8u);
    }
    uint8_t mix[136], dig[32];
    for (size_t c = 0u; c < chunks; ++c) {
        memcpy(mix, raw + c * 64u, 64u);
        memcpy(mix + 64u, hw + c * 64u, 64u);
        uint64_t ctr = (uint64_t)c;
        for (int b = 0; b < 8; ++b) mix[128 + b] = (uint8_t)(ctr >> (b * 8));
        bb_sha256(mix, sizeof(mix), dig);
        size_t off = c * 32u, take = (len - off < 32u) ? (len - off) : 32u;
        memcpy(dst + off, dig, take);
    }
    bb_secure_zeroize(mix, sizeof(mix));
    bb_secure_zeroize(dig, sizeof(dig));
    bb_locked_free(raw, chunks * 64u, l1);
    bb_locked_free(hw, chunks * 64u, l2);
    return 1;
}

static void bb_u128_load_be(const uint8_t b[16], uint64_t* hi, uint64_t* lo) {
    *hi = 0; *lo = 0;
    for (int i = 0; i < 8; ++i) {
        *hi = (*hi << 8) | (uint64_t)b[i];
        *lo = (*lo << 8) | (uint64_t)b[8 + i];
    }
}

static void bb_u128_store_be(uint64_t hi, uint64_t lo, uint8_t b[16]) {
    for (int i = 0; i < 8; ++i) {
        b[7 - i]  = (uint8_t)(hi >> (i * 8));
        b[15 - i] = (uint8_t)(lo >> (i * 8));
    }
}

static void bb_gf128_mul_scalar(uint64_t xh, uint64_t xl, uint64_t yh, uint64_t yl, uint64_t* oh, uint64_t* ol) {
    uint64_t zh = 0, zl = 0, vh = yh, vl = yl;
    for (int i = 0; i < 128; ++i) {
        uint64_t bit = (i < 64) ? ((xh >> (63 - i)) & 1ull) : ((xl >> (127 - i)) & 1ull);
        uint64_t m = 0ull - bit;
        zh ^= vh & m; zl ^= vl & m;
        uint64_t rm = 0ull - (vl & 1ull);
        vl = (vl >> 1) | (vh << 63);
        vh = (vh >> 1) ^ (0xE100000000000000ull & rm);
    }
    *oh = zh; *ol = zl;
}

#if defined(BB_X86_64) && defined(BB_TARGET_PCLMUL) && defined(BB_INLINE_PCLMUL)
static uint64_t bb_rev64(uint64_t x) {
    x = ((x >> 1) & 0x5555555555555555ull) | ((x & 0x5555555555555555ull) << 1);
    x = ((x >> 2) & 0x3333333333333333ull) | ((x & 0x3333333333333333ull) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0Full) | ((x & 0x0F0F0F0F0F0F0F0Full) << 4);
    x = ((x >> 8) & 0x00FF00FF00FF00FFull) | ((x & 0x00FF00FF00FF00FFull) << 8);
    x = ((x >> 16) & 0x0000FFFF0000FFFFull) | ((x & 0x0000FFFF0000FFFFull) << 16);
    return (x >> 32) | (x << 32);
}

BB_INLINE_PCLMUL void bb_gf128_mul_reflected_step(uint64_t* a_lo, uint64_t* a_hi, uint64_t b_lo, uint64_t b_hi) {
    __m128i a = _mm_set_epi64x((long long)(*a_hi), (long long)(*a_lo));
    __m128i b = _mm_set_epi64x((long long)b_hi, (long long)b_lo);
    __m128i p00 = _mm_clmulepi64_si128(a, b, 0x00);
    __m128i p11 = _mm_clmulepi64_si128(a, b, 0x11);
    __m128i pm = _mm_xor_si128(_mm_clmulepi64_si128(a, b, 0x01), _mm_clmulepi64_si128(a, b, 0x10));
    uint64_t v00l = (uint64_t)_mm_cvtsi128_si64(p00), v00h = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(p00, 8));
    uint64_t v11l = (uint64_t)_mm_cvtsi128_si64(p11), v11h = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(p11, 8));
    uint64_t vml  = (uint64_t)_mm_cvtsi128_si64(pm),  vmh  = (uint64_t)_mm_cvtsi128_si64(_mm_srli_si128(pm, 8));
    uint64_t lol = v00l, loh = v00h ^ vml;
    uint64_t hil = v11l ^ vmh, hih = v11h;
    uint64_t ovr = (hih >> 57) ^ (hih >> 62) ^ (hih >> 63);
    uint64_t red_ovr = ovr ^ (ovr << 1) ^ (ovr << 2) ^ (ovr << 7);
    uint64_t rhl = hil ^ (hil << 1) ^ (hil << 2) ^ (hil << 7) ^ red_ovr;
    uint64_t rhh = hih ^ (hih << 1) ^ (hih << 2) ^ (hih << 7) ^ (hil >> 63) ^ (hil >> 62) ^ (hil >> 57);
    *a_lo = lol ^ rhl;
    *a_hi = loh ^ rhh;
}

static BB_TARGET_PCLMUL void bb_gf128_mul_pclmul(uint64_t xh, uint64_t xl, uint64_t yh, uint64_t yl, uint64_t* oh, uint64_t* ol) {
    uint64_t a_lo = bb_rev64(xh), a_hi = bb_rev64(xl);
    uint64_t b_lo = bb_rev64(yh), b_hi = bb_rev64(yl);
    bb_gf128_mul_reflected_step(&a_lo, &a_hi, b_lo, b_hi);
    *oh = bb_rev64(a_lo);
    *ol = bb_rev64(a_hi);
}

static BB_TARGET_PCLMUL void bb_ghash_feed_pclmul(uint64_t* acc_lo, uint64_t* acc_hi, uint64_t h_lo, uint64_t h_hi, const uint8_t* data, size_t len) {
    for (size_t off = 0u; off < len; off += 16u) {
        uint8_t blk[16]; memset(blk, 0, 16u);
        size_t take = (len - off < 16u) ? (len - off) : 16u;
        memcpy(blk, data + off, take);
        uint64_t bh, bl; bb_u128_load_be(blk, &bh, &bl);
        *acc_lo ^= bb_rev64(bh);
        *acc_hi ^= bb_rev64(bl);
        bb_gf128_mul_reflected_step(acc_lo, acc_hi, h_lo, h_hi);
    }
}
#endif

void bb_gf128_mul_raw(uint64_t xh, uint64_t xl, uint64_t yh, uint64_t yl, uint64_t* oh, uint64_t* ol) {
    if (!oh || !ol) return;
#if defined(BB_X86_64) && defined(BB_TARGET_PCLMUL) && defined(BB_INLINE_PCLMUL)
    if (bb_query_cpuid_caps() & BB_CAP_PCLMULQDQ) {
        bb_gf128_mul_pclmul(xh, xl, yh, yl, oh, ol);
        return;
    }
#endif
    bb_gf128_mul_scalar(xh, xl, yh, yl, oh, ol);
}

static void bb_ghash_feed(uint64_t* ah, uint64_t* al, uint64_t hh, uint64_t hl, const uint8_t* data, size_t len) {
    for (size_t off = 0u; off < len; off += 16u) {
        uint8_t blk[16]; memset(blk, 0, 16u);
        size_t take = (len - off < 16u) ? (len - off) : 16u;
        memcpy(blk, data + off, take);
        uint64_t bh, bl; bb_u128_load_be(blk, &bh, &bl);
        bb_gf128_mul_scalar(*ah ^ bh, *al ^ bl, hh, hl, ah, al);
    }
}

void bb_cw_gf128_mac(const uint8_t r_key[16], const uint8_t s_mask[16], const uint8_t* aad, size_t aad_len, const uint8_t* msg, size_t msg_len, uint8_t out_tag[16]) {
    if (!r_key || !s_mask || !out_tag) return;
    uint64_t hh, hl, sh, sl, ah = 0, al = 0;
    bb_u128_load_be(r_key, &hh, &hl); bb_u128_load_be(s_mask, &sh, &sl);
    uint8_t len_blk[16];
    uint64_t abits = (uint64_t)aad_len * 8ull, mbits = (uint64_t)msg_len * 8ull;
    for (int i = 0; i < 8; ++i) {
        len_blk[7 - i]  = (uint8_t)(abits >> (i * 8));
        len_blk[15 - i] = (uint8_t)(mbits >> (i * 8));
    }
#if defined(BB_X86_64) && defined(BB_TARGET_PCLMUL) && defined(BB_INLINE_PCLMUL)
    if (bb_query_cpuid_caps() & BB_CAP_PCLMULQDQ) {
        /* Stay in bit-reversed domain across AAD, message, and len_blk (~2x faster). */
        uint64_t h_lo = bb_rev64(hh), h_hi = bb_rev64(hl);
        uint64_t acc_lo = 0, acc_hi = 0;
        if (aad && aad_len > 0u) bb_ghash_feed_pclmul(&acc_lo, &acc_hi, h_lo, h_hi, aad, aad_len);
        if (msg && msg_len > 0u) bb_ghash_feed_pclmul(&acc_lo, &acc_hi, h_lo, h_hi, msg, msg_len);
        bb_ghash_feed_pclmul(&acc_lo, &acc_hi, h_lo, h_hi, len_blk, 16u);
        ah = bb_rev64(acc_lo); al = bb_rev64(acc_hi);
        bb_u128_store_be(ah ^ sh, al ^ sl, out_tag);
        return;
    }
#endif
    if (aad && aad_len > 0u) bb_ghash_feed(&ah, &al, hh, hl, aad, aad_len);
    if (msg && msg_len > 0u) bb_ghash_feed(&ah, &al, hh, hl, msg, msg_len);
    bb_ghash_feed(&ah, &al, hh, hl, len_blk, 16u);
    bb_u128_store_be(ah ^ sh, al ^ sl, out_tag);
}

int bb_cw_gf128_verify(const uint8_t r_key[16], const uint8_t s_mask[16], const uint8_t* aad, size_t aad_len, const uint8_t* msg, size_t msg_len, const uint8_t tag[16]) {
    if (!r_key || !s_mask || !tag) return 0;
    uint8_t expected[16];
    bb_cw_gf128_mac(r_key, s_mask, aad, aad_len, msg, msg_len, expected);
    int ok = bb_ct_eq_bytes(expected, tag, 16u);
    bb_secure_zeroize(expected, sizeof(expected));
    return ok;
}

static uint8_t bb_gf256_mul(uint8_t a, uint8_t b) {
    uint8_t p = 0u;
    for (int i = 0; i < 8; ++i) {
        p ^= (uint8_t)(a & (uint8_t)(0u - (b & 1u)));
        a = (uint8_t)((a << 1) ^ (0x1Bu & (uint8_t)(0u - ((a >> 7) & 1u))));
        b >>= 1;
    }
    return p;
}

static uint8_t bb_gf256_inv(uint8_t a) {
    uint8_t base = a, acc = 1u, exp = 254u;
    for (int i = 0; i < 8; ++i) {
        uint8_t bit = (uint8_t)(0u - (exp & 1u));
        acc = (uint8_t)((acc & (uint8_t)(~bit)) | (bb_gf256_mul(acc, base) & bit));
        base = bb_gf256_mul(base, base);
        exp >>= 1;
    }
    return acc;
}

#if defined(BB_X86_64) && defined(BB_TARGET_AVX2_FMA)
static BB_TARGET_AVX2_FMA size_t bb_gf256_mul_add_avx2(uint8_t* dst, const uint8_t* src, size_t len, uint8_t coeff) {
    size_t i = 0u;
    uint8_t lo_t[16], hi_t[16];
    for (int k = 0; k < 16; ++k) {
        lo_t[k] = bb_gf256_mul((uint8_t)k, coeff);
        hi_t[k] = bb_gf256_mul((uint8_t)(k << 4), coeff);
    }
    __m256i tlo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)lo_t));
    __m256i thi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)hi_t));
    __m256i mlo = _mm256_set1_epi8(0x0F);
    for (; i + 32u <= len; i += 32u) {
        __m256i s = _mm256_loadu_si256((const __m256i*)(src + i));
        __m256i d = _mm256_loadu_si256((const __m256i*)(dst + i));
        __m256i p = _mm256_xor_si256(
            _mm256_shuffle_epi8(tlo, _mm256_and_si256(s, mlo)),
            _mm256_shuffle_epi8(thi, _mm256_and_si256(_mm256_srli_epi16(s, 4), mlo)));
        _mm256_storeu_si256((__m256i*)(dst + i), _mm256_xor_si256(d, p));
    }
    _mm256_zeroupper();
    bb_secure_zeroize(lo_t, sizeof(lo_t));
    bb_secure_zeroize(hi_t, sizeof(hi_t));
    return i;
}
#endif

static void bb_gf256_mul_add_slice(uint8_t* dst, const uint8_t* src, size_t len, uint8_t coeff) {
    if (coeff == 0u || len == 0u) return;
    if (coeff == 1u) {
        bb_xor_bytes(dst, src, len);
        return;
    }
    size_t i = 0u;
#if defined(BB_X86_64) && defined(BB_TARGET_AVX2_FMA)
    if ((bb_query_cpuid_caps() & BB_CAP_AVX2_FMA) && len >= 32u) {
        i = bb_gf256_mul_add_avx2(dst, src, len, coeff);
    }
#endif
    for (; i < len; ++i) dst[i] ^= bb_gf256_mul(src[i], coeff);
}

static void bb_shamir_hash(uint8_t x, uint8_t k, uint8_t n, const uint8_t* data, size_t len, uint8_t out32[32]) {
    static const uint8_t tag[] = "BB_SHAMIR_V1";
    uint8_t meta[3] = { x, k, n }, len_le[8];
    uint64_t l64 = (uint64_t)len;
    for (int i = 0; i < 8; ++i) len_le[i] = (uint8_t)(l64 >> (i * 8));
    bb_sha256_ctx_t ctx;
    bb_sha256_init(&ctx);
    bb_sha256_update(&ctx, tag, 12u);
    bb_sha256_update(&ctx, meta, 3u);
    bb_sha256_update(&ctx, len_le, 8u);
    bb_sha256_update(&ctx, data, len);
    bb_sha256_final(&ctx, out32);
}

int bb_shamir_split_gf256(const uint8_t* secret, size_t len, uint8_t k, uint8_t n, uint8_t* out_xs, uint8_t* out_shares, uint8_t* out_hashes32) {
    if (!secret || !out_xs || !out_shares || !out_hashes32 || len == 0u || k < 2u || n < k) return 0;
    size_t deg = (size_t)(k - 1u);
    if (deg > SIZE_MAX / len || (size_t)n > SIZE_MAX / len) return 0;
    int lc = 0, la = 0, lt = 0;
    uint8_t* coeffs = bb_locked_alloc(deg * len, &lc);
    uint8_t* acc = bb_locked_alloc(len, &la);
    uint8_t* tmp = bb_locked_alloc(len, &lt);
    if (!coeffs || !acc || !tmp || !bb_its_random_bytes(coeffs, deg * len)) {
        bb_locked_free(coeffs, deg * len, lc);
        bb_locked_free(acc, len, la);
        bb_locked_free(tmp, len, lt);
        return 0;
    }
    for (unsigned int s = 0u; s < (unsigned int)n; ++s) {
        uint8_t x = (uint8_t)(s + 1u);
        out_xs[s] = x;
        memcpy(acc, coeffs + (deg - 1u) * len, len);
        for (size_t d = deg - 1u; d > 0u; --d) {
            memset(tmp, 0, len);
            bb_gf256_mul_add_slice(tmp, acc, len, x);
            const uint8_t* cs = coeffs + (d - 1u) * len;
            bb_xor_bytes(tmp, cs, len);
            uint8_t* sw = acc; acc = tmp; tmp = sw;
            int ls = la; la = lt; lt = ls;
        }
        uint8_t* dst = out_shares + (size_t)s * len;
        memcpy(dst, secret, len);
        bb_gf256_mul_add_slice(dst, acc, len, x);
        bb_shamir_hash(x, k, n, dst, len, out_hashes32 + (size_t)s * 32u);
    }
    bb_locked_free(coeffs, deg * len, lc);
    bb_locked_free(acc, len, la);
    bb_locked_free(tmp, len, lt);
    return 1;
}

int bb_shamir_reconstruct_gf256(const uint8_t* xs, const uint8_t* shares, const uint8_t* hashes32, uint8_t k, uint8_t n, size_t len, uint8_t* out_secret) {
    if (!xs || !shares || !hashes32 || !out_secret || len == 0u || k < 2u || n < k) return 0;
    uint8_t dig[32];
    int ok = 1;
    for (unsigned int i = 0u; i < (unsigned int)k; ++i) {
        if (xs[i] == 0u) { ok = 0; break; }
        for (unsigned int j = i + 1u; j < (unsigned int)k; ++j) {
            if (xs[i] == xs[j]) { ok = 0; break; }
        }
        if (!ok) break;
        bb_shamir_hash(xs[i], k, n, shares + (size_t)i * len, len, dig);
        if (!bb_ct_eq_bytes(dig, hashes32 + (size_t)i * 32u, 32u)) { ok = 0; break; }
    }
    bb_secure_zeroize(dig, sizeof(dig));
    if (!ok) return 0;
    memset(out_secret, 0, len);
    for (unsigned int i = 0u; i < (unsigned int)k; ++i) {
        uint8_t num = 1u, den = 1u;
        for (unsigned int j = 0u; j < (unsigned int)k; ++j) {
            if (i != j) {
                num = bb_gf256_mul(num, xs[j]);
                den = bb_gf256_mul(den, (uint8_t)(xs[j] ^ xs[i]));
            }
        }
        uint8_t lam = bb_gf256_mul(num, bb_gf256_inv(den));
        bb_gf256_mul_add_slice(out_secret, shares + (size_t)i * len, len, lam);
    }
    return 1;
}
#endif /* BB_WITH_ITSEC */
"##;

fn build_blood_bindings(with_itsec: bool) -> String {
    let mut b = String::from(
        "// blood_boost_rt.blood — Complete C-ABI FFI bindings for local Blood packages (`allow_ffi: true`).\n\
         // Build `blood_boost_rt.dll`/`.so`/`.dylib` via `build_ffi.ps1` or `build_ffi.sh`.\n\n\
         extern \"C\" {\n\
             fn bb_rt_caps() -> u32;\n\
             fn bb_fast_rsqrt_f32(src: *const f32, dst: *mut f32, n: usize);\n\
             fn bb_fast_asinh_f32(src: *const f32, dst: *mut f32, n: usize);\n\
             fn bb_fast_exp_f32(src: *const f32, dst: *mut f32, n: usize);\n\
             fn bb_fast_sincos_f32(src: *const f32, dst_sin: *mut f32, dst_cos: *mut f32, n: usize);\n\
             fn bb_fast_atan2_f32(ys: *const f32, xs: *const f32, dst: *mut f32, n: usize);\n\
             fn bb_fast_log2_f32(src: *const f32, dst: *mut f32, n: usize);\n\
             fn bb_fast_tanh_f32(src: *const f32, dst: *mut f32, n: usize);\n\
             fn bb_sum2_f64(xs: *const f64, n: usize) -> f64;\n\
             fn bb_dot2_f64(a: *const f64, b: *const f64, n: usize) -> f64;\n\
             fn bb_fastmod_u32_inv(divisor: u32) -> u64;\n\
             fn bb_fastmod_u32_rem_raw(divisor: u32, inv_m: u64, n: u32) -> u32;\n\
             fn bb_morton_encode_64(x: u32, y: u32) -> u64;\n\
             fn bb_morton_decode_64(z: u64, out_x: *mut u32, out_y: *mut u32);\n\
             fn bb_baltrit_and_raw(ap: u64, an: u64, bp: u64, bn: u64, out_p: *mut u64, out_n: *mut u64);\n\
             fn bb_baltrit_or_raw(ap: u64, an: u64, bp: u64, bn: u64, out_p: *mut u64, out_n: *mut u64);\n\
             fn bb_baltrit_dot_raw(ap: u64, an: u64, bp: u64, bn: u64) -> i32;\n\
             fn bb_dot_f32(a: *const f32, b: *const f32, n: usize) -> f32;\n\
             fn bb_saxpy_f32(alpha: f32, x: *const f32, y: *mut f32, n: usize);\n\
             fn bb_rmsnorm_f32(src: *const f32, weight: *const f32, dst: *mut f32, n: usize, eps: f32);\n\
             fn bb_softmax_f32(src: *const f32, dst: *mut f32, n: usize);\n\
             fn bb_act_transpose_i8_64(x: *const i8, cols: usize, out_planes8: *mut u64);\n\
             fn bb_baltrit_gemv_w158a8(w_pos: *const u64, w_neg: *const u64, rows: usize, words_per_row: usize, x: *const i8, cols: usize, out_rows: *mut i32);\n\
             fn bb_goldilocks_mul(a: u64, b: u64) -> u64;\n\
             fn bb_poly4_snake_enc16(pairs: u64) -> u64;\n\
             fn bb_poly4_snake_dec16(n: u64) -> u64;\n\
             fn bb_xor_bytes(dst: *mut u8, src: *const u8, len: usize);\n",
    );
    if with_itsec {
        b.push_str(
            "    fn bb_secure_zeroize(ptr: *mut u8, len: usize);\n\
                 fn bb_ct_eq_bytes(a: *const u8, b: *const u8, len: usize) -> i32;\n\
                 fn bb_locked_alloc(len: usize, out_locked: *mut i32) -> *mut u8;\n\
                 fn bb_locked_free(ptr: *mut u8, len: usize, locked: i32);\n\
                 fn bb_sha256(msg: *const u8, len: usize, out32: *mut u8);\n\
                 fn bb_its_random_bytes(dst: *mut u8, len: usize) -> i32;\n\
                 fn bb_gf128_mul_raw(xh: u64, xl: u64, yh: u64, yl: u64, oh: *mut u64, ol: *mut u64);\n\
                 fn bb_cw_gf128_mac(r_key: *const u8, s_mask: *const u8, aad: *const u8, aad_len: usize, msg: *const u8, msg_len: usize, out_tag: *mut u8);\n\
                 fn bb_cw_gf128_verify(r_key: *const u8, s_mask: *const u8, aad: *const u8, aad_len: usize, msg: *const u8, msg_len: usize, tag: *const u8) -> i32;\n\
                 fn bb_shamir_split_gf256(secret: *const u8, len: usize, k: u8, n: u8, out_xs: *mut u8, out_shares: *mut u8, out_hashes32: *mut u8) -> i32;\n\
                 fn bb_shamir_reconstruct_gf256(xs: *const u8, shares: *const u8, hashes32: *const u8, k: u8, n: u8, len: usize, out_secret: *mut u8) -> i32;\n",
        );
    }
    b.push_str("}\n");
    b
}

const PACKAGE_BLOOD: &str = r#"// Local Blood package manifest enabling C-ABI FFI for `blood_boost_rt`.
package blood_boost_rt {
    version: "1.3.0",
    allow_ffi: true,
}
"#;

fn build_test_c(with_itsec: bool) -> String {
    let mut t = String::from(
        "#include \"blood_boost_rt.h\"\n\
         #include <assert.h>\n\
         #include <math.h>\n\
         #include <stdio.h>\n\
         #include <string.h>\n\
         int main(void) {\n\
             uint32_t caps = bb_rt_caps();\n\
             bb_fast_rsqrt_f32(NULL, NULL, 0);\n\
             assert(bb_sum2_f64(NULL, 0) == 0.0 && bb_dot2_f64(NULL, NULL, 0) == 0.0);\n\
             float xs[16] = {0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 9.0f, 16.0f, 25.0f, -1.0f, 0.0f, -0.0f, NAN, INFINITY, -INFINITY, 1e6f, -3.5f};\n\
             float o1[16] = {0}, o2[16] = {0};\n\
             bb_fast_rsqrt_f32(xs, o1, 16);\n\
             for (int i = 0; i < 8; ++i) assert(fabsf(o1[i] - 1.0f / sqrtf(xs[i])) < 1e-4f);\n\
             assert(o1[8] == 0.0f && o1[9] == 0.0f && o1[10] == 0.0f && o1[11] == 0.0f && o1[12] == 0.0f && o1[13] == 0.0f);\n\
             float ex[8] = {1e-37f, 1e38f, 1e-20f, 1e20f, 1e-10f, 1e10f, 1.0f, 4.0f}, eo[8] = {0};\n\
             bb_fast_rsqrt_f32(ex, eo, 8);\n\
             for (int i = 0; i < 8; ++i) assert(isfinite(eo[i]) && eo[i] > 0.0f && fabsf(eo[i] - 1.0f / sqrtf(ex[i])) / (1.0f / sqrtf(ex[i])) < 1e-3f);\n\
             bb_fast_asinh_f32(xs, o1, 16);\n\
             for (int i = 0; i < 11; ++i) assert(fabsf(o1[i] - asinhf(xs[i])) < 5e-5f);\n\
             assert(isnan(o1[11]) && isinf(o1[12]) && o1[12] > 0.0f && isinf(o1[13]) && o1[13] < 0.0f);\n\
             bb_fast_exp_f32(xs, o1, 16);\n\
             for (int i = 0; i < 8; ++i) assert(fabsf(o1[i] - expf(xs[i])) / expf(xs[i]) < 5e-5f);\n\
             assert(isnan(o1[11]) && isfinite(o1[12]) && isfinite(o1[13]));\n\
             bb_fast_log2_f32(xs, o1, 16);\n\
             for (int i = 0; i < 8; ++i) assert(fabsf(o1[i] - log2f(xs[i])) < 5e-5f);\n\
             assert(isnan(o1[11]) && isinf(o1[12]) && o1[12] > 0.0f);\n\
             bb_fast_tanh_f32(xs, o1, 16);\n\
             for (int i = 0; i < 11; ++i) assert(fabsf(o1[i] - tanhf(xs[i])) < 5e-5f);\n\
             assert(isnan(o1[11]) && o1[12] == 1.0f && o1[13] == -1.0f);\n\
             bb_fast_sincos_f32(xs, o1, o2, 16);\n\
             for (int i = 0; i < 11; ++i) { assert(fabsf(o1[i] - sinf(xs[i])) < 5e-5f); assert(fabsf(o2[i] - cosf(xs[i])) < 5e-5f); }\n\
             assert(isnan(o1[11]) && isnan(o2[11]));\n\
             assert(fabsf(o1[14] - sinf(1e6f)) < 1e-5f && fabsf(o2[14] - cosf(1e6f)) < 1e-5f);\n\
             float ys[16] = {1.0f, -1.0f, 0.5f, -2.0f, 3.0f, -4.0f, 0.0f, 1.0f, 1.0f, 0.0f, -1.0f, NAN, INFINITY, -1.0f, 2.0f, 3.0f};\n\
             bb_fast_atan2_f32(ys, xs, o1, 16);\n\
             for (int i = 0; i < 11; ++i) assert(fabsf(o1[i] - atan2f(ys[i], xs[i])) < 5e-5f);\n\
             assert(isnan(o1[11]));\n\
             float zy[8] = {0.0f, -0.0f, 0.0f, -0.0f, 1.0f, -1.0f, 0.0f, -0.0f};\n\
             float zx[8] = {-0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -1.0f, -1.0f};\n\
             bb_fast_atan2_f32(zy, zx, o1, 8);\n\
             assert(fabsf(o1[0] - 3.14159265f) < 1e-5f && fabsf(o1[1] + 3.14159265f) < 1e-5f);\n\
             assert(fabsf(o1[6] - 3.14159265f) < 1e-5f && fabsf(o1[7] + 3.14159265f) < 1e-5f);\n\
             double sv[4] = {1e16, 1.0, -1e16, 2.0};\n\
             assert(fabs(bb_sum2_f64(sv, 4) - 3.0) < 1e-12);\n\
             double a[4] = {1e8, 1.0, -1e8, 3.0}, b[4] = {1e8, 1.0, 1e8, 1.0};\n\
             assert(fabs(bb_dot2_f64(a, b, 4) - 4.0) < 1e-12);\n\
             uint32_t divs[5] = {0u, 1u, 3u, 65521u, UINT32_MAX};\n\
             for (int di = 0; di < 5; ++di) {\n\
                 uint32_t d = divs[di], eff = d ? d : 1u;\n\
                 bb_fastmod_u32_t fm = bb_fastmod_u32_init(d);\n\
                 uint64_t inv = bb_fastmod_u32_inv(d);\n\
                 assert(bb_fastmod_u32_rem(fm, 1234567u) == 1234567u % eff);\n\
                 assert(bb_fastmod_u32_rem_raw(d, inv, UINT32_MAX) == UINT32_MAX % eff);\n\
                 assert(bb_fastmod_u32_divisible(fm, eff) == 1);\n\
             }\n\
             uint32_t mx = 0, my = 0;\n\
             bb_morton_decode_64(bb_morton_encode_64(12345u, 54321u), &mx, &my);\n\
             assert(mx == 12345u && my == 54321u);\n\
             bb_baltrit64_t t1 = {0x5ull, 0x2ull}, t2 = {0x1ull, 0x4ull};\n\
             assert(bb_baltrit_dot(t1, t2) == 0 && bb_baltrit_and(t1, t2).pos == 0x1ull && bb_baltrit_or(t1, t2).pos == 0x5ull);\n\
             uint64_t bp = 0, bn = 0;\n\
             bb_baltrit_and_raw(t1.pos, t1.neg, t2.pos, t2.neg, &bp, &bn);\n\
             assert(bp == 0x1ull && bn == 0x6ull);\n\
             bb_baltrit_or_raw(t1.pos, t1.neg, t2.pos, t2.neg, &bp, &bn);\n\
             assert(bp == 0x5ull && bn == 0x0ull);\n\
             assert(bb_baltrit_dot_raw(t1.pos, t1.neg, t2.pos, t2.neg) == 0);\n\
             float sub[8] = {1e-40f, 1e-39f, 1e-42f, 1.0f, 4.0f, 9.0f, 16.0f, 25.0f}, subo[8] = {0};\n\
             bb_fast_rsqrt_f32(sub, subo, 8);\n\
             assert(isfinite(subo[0]) && subo[0] > 1e19f && isfinite(subo[2]) && subo[2] > 1e20f);\n\
             float sc_in[10] = {0.1f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 5e4f}, sc_ref_s[10], sc_ref_c[10], sc_c[10];\n\
             for (int i = 0; i < 10; ++i) { sc_ref_s[i] = sinf(sc_in[i]); sc_ref_c[i] = cosf(sc_in[i]); }\n\
             bb_fast_sincos_f32(sc_in, sc_in, sc_c, 10);\n\
             for (int i = 0; i < 10; ++i) { assert(fabsf(sc_in[i] - sc_ref_s[i]) < 5e-5f && fabsf(sc_c[i] - sc_ref_c[i]) < 5e-5f); }\n\
             double sv12[12] = {1e16, 1e16, 1e16, 1e16, 1.0, 2.0, 3.0, 4.0, -1e16, -1e16, -1e16, -1e16};\n\
             assert(fabs(bb_sum2_f64(sv12, 12) - 10.0) < 1e-12);\n\
             double da12[12] = {1e8, 1e8, 1e8, 1e8, 1.0, 2.0, 3.0, 4.0, -1e8, -1e8, -1e8, -1e8};\n\
             double db12[12] = {1e8, 1e8, 1e8, 1e8, 1.0, 1.0, 1.0, 1.0, 1e8, 1e8, 1e8, 1e8};\n\
             assert(fabs(bb_dot2_f64(da12, db12, 12) - 10.0) < 1e-12);\n\
             float vf1[19], vf2[19], vr[19];\n\
             for (int i = 0; i < 19; ++i) { vf1[i] = (float)(i + 1); vf2[i] = (float)(i % 5) - 2.0f; }\n\
             float exp_dot = 0.0f; for (int i = 0; i < 19; ++i) exp_dot += vf1[i] * vf2[i];\n\
             assert(fabsf(bb_dot_f32(vf1, vf2, 19) - exp_dot) < 1e-3f);\n\
             float vy[19]; memcpy(vy, vf2, sizeof(vy)); bb_saxpy_f32(2.5f, vf1, vy, 19);\n\
             for (int i = 0; i < 19; ++i) assert(fabsf(vy[i] - (vf2[i] + 2.5f * vf1[i])) < 1e-4f);\n\
             memcpy(vr, vf1, sizeof(vr)); bb_rmsnorm_f32(vr, NULL, vr, 19, 1e-6f);\n\
             float rms_sq = bb_dot_f32(vr, vr, 19) / 19.0f;\n\
             assert(fabsf(rms_sq - 1.0f) < 1e-3f);\n\
             float wt[19]; for (int i = 0; i < 19; ++i) wt[i] = 2.0f;\n\
             bb_rmsnorm_f32(vf1, wt, vr, 19, 1e-6f);\n\
             assert(fabsf(bb_dot_f32(vr, vr, 19) / 19.0f - 4.0f) < 5e-3f);\n\
             float lg[11] = {1000.0f, 1001.0f, 1002.0f, 999.0f, 1000.5f, 998.0f, 1001.5f, 1000.0f, 999.5f, 1000.25f, 1001.25f};\n\
             bb_softmax_f32(lg, lg, 11);\n\
             float ssum = 0.0f; for (int i = 0; i < 11; ++i) { assert(lg[i] > 0.0f && isfinite(lg[i])); ssum += lg[i]; }\n\
             assert(fabsf(ssum - 1.0f) < 1e-4f);\n\
             uint64_t wp[10] = {0}, wn[10] = {0}; int8_t vx[70]; int32_t go[5] = {0};\n\
             for (int c = 0; c < 70; ++c) vx[c] = (int8_t)((c * 13) % 251 - 125);\n\
             for (int r = 0; r < 5; ++r) {\n\
                 for (int c = 0; c < 70; ++c) {\n\
                     int t = ((r * 7 + c * 3) % 3) - 1;\n\
                     if (t > 0) wp[r * 2 + (c / 64)] |= (1ull << (c % 64));\n\
                     else if (t < 0) wn[r * 2 + (c / 64)] |= (1ull << (c % 64));\n\
                 }\n\
             }\n\
             bb_baltrit_gemv_w158a8(wp, wn, 5, 2, vx, 70, go);\n\
             for (int r = 0; r < 5; ++r) {\n\
                 int32_t exp_g = 0;\n\
                 for (int c = 0; c < 70; ++c) {\n\
                     int t = ((r * 7 + c * 3) % 3) - 1;\n\
                     exp_g += t * (int32_t)vx[c];\n\
                 }\n\
                 assert(go[r] == exp_g);\n\
             }\n\
             assert(bb_goldilocks_mul(0xFFFFFFFF00000000ull, 0xFFFFFFFF00000000ull) == 1ull);\n\
             assert(bb_goldilocks_mul(1ull << 32, 1ull << 32) == 0xFFFFFFFFull);\n\
             assert(bb_poly4_snake_dec16(bb_poly4_snake_enc16(0x0123456789ABCDEFull)) == 0x0123456789ABCDEFull);\n\
             uint8_t xb[73], xs2[73], xref[73];\n\
             for (int i = 0; i < 73; ++i) { xb[i] = (uint8_t)(i * 3); xs2[i] = (uint8_t)(i * 11 + 5); xref[i] = (uint8_t)(xb[i] ^ xs2[i]); }\n\
             bb_xor_bytes(xb, xs2, 73); assert(memcmp(xb, xref, 73) == 0);\n",
    );
    if with_itsec {
        t.push_str(
            "    uint8_t d0[32], d1[32], b56[56], b64[64], b128[128];\n\
                 memset(b56, 0x41, 56); memset(b64, 0x42, 64); memset(b128, 0x43, 128);\n\
                 bb_sha256((const uint8_t*)\"\", 0, d0);\n\
                 assert(d0[0] == 0xe3 && d0[1] == 0xb0 && d0[31] == 0x55);\n\
                 bb_sha256((const uint8_t*)\"abc\", 3, d1);\n\
                 assert(d1[0] == 0xba && d1[1] == 0x78 && d1[2] == 0x16 && d1[3] == 0xbf);\n\
                 bb_sha256(b56, 56, d0); bb_sha256(b64, 64, d0); bb_sha256(b128, 128, d0);\n\
                 uint64_t gh = 0, gl = 0;\n\
                 bb_gf128_mul_raw(0x66E94BD4EF8A2C3Bull, 0x884CFA59CA342B2Eull, 0x0388DACE60B6A392ull, 0xF328C2B971B2FE78ull, &gh, &gl);\n\
                 assert(gh == 0x5E2EC74691706288ull && gl == 0x2C85B0685353DEB7ull);\n\
                 uint8_t rnd[32] = {0};\n\
                 assert(bb_its_random_bytes(rnd, 32) == 1);\n\
                 uint8_t tag[16], ref_tag[16], aad53[53], msg211[211];\n\
                 for (int i = 0; i < 53; ++i) aad53[i] = (uint8_t)(i * 3 + 1);\n\
                 for (int i = 0; i < 211; ++i) msg211[i] = (uint8_t)(i * 5 + 7);\n\
                 bb_cw_gf128_mac(rnd, rnd + 16, aad53, 53, msg211, 211, tag);\n\
                 assert(bb_cw_gf128_verify(rnd, rnd + 16, aad53, 53, msg211, 211, tag) == 1);\n\
                 { uint64_t hh = 0, hl = 0, sh = 0, sl = 0, ah = 0, al = 0;\n\
                   for (int k = 0; k < 8; ++k) { hh = (hh << 8) | rnd[k]; hl = (hl << 8) | rnd[8 + k]; sh = (sh << 8) | rnd[16 + k]; sl = (sl << 8) | rnd[24 + k]; }\n\
                   for (size_t off = 0; off < 53; off += 16) { uint8_t blk[16] = {0}; size_t tk = (53 - off < 16) ? (53 - off) : 16; memcpy(blk, aad53 + off, tk); uint64_t bh = 0, bl = 0; for (int k = 0; k < 8; ++k) { bh = (bh << 8) | blk[k]; bl = (bl << 8) | blk[8 + k]; } bb_gf128_mul_raw(ah ^ bh, al ^ bl, hh, hl, &ah, &al); }\n\
                   for (size_t off = 0; off < 211; off += 16) { uint8_t blk[16] = {0}; size_t tk = (211 - off < 16) ? (211 - off) : 16; memcpy(blk, msg211 + off, tk); uint64_t bh = 0, bl = 0; for (int k = 0; k < 8; ++k) { bh = (bh << 8) | blk[k]; bl = (bl << 8) | blk[8 + k]; } bb_gf128_mul_raw(ah ^ bh, al ^ bl, hh, hl, &ah, &al); }\n\
                   uint64_t lb_h = 53ull * 8ull, lb_l = 211ull * 8ull;\n\
                   bb_gf128_mul_raw(ah ^ lb_h, al ^ lb_l, hh, hl, &ah, &al);\n\
                   ah ^= sh; al ^= sl;\n\
                   for (int k = 0; k < 8; ++k) { ref_tag[7 - k] = (uint8_t)(ah >> (k * 8)); ref_tag[15 - k] = (uint8_t)(al >> (k * 8)); }\n\
                   assert(memcmp(tag, ref_tag, 16) == 0); }\n\
                 msg211[0] ^= 1u;\n\
                 assert(bb_cw_gf128_verify(rnd, rnd + 16, aad53, 53, msg211, 211, tag) == 0);\n\
                 uint8_t sec[73]; for (int i = 0; i < 73; ++i) sec[i] = (uint8_t)(i * 7 + 3);\n\
                 uint8_t xs_s[5], sh[5 * 73], hh_s[5 * 32], rec[73];\n\
                 assert(bb_shamir_split_gf256(sec, 73, 3, 5, xs_s, sh, hh_s) == 1);\n\
                 assert(bb_shamir_reconstruct_gf256(xs_s, sh, hh_s, 3, 5, 73, rec) == 1);\n\
                 assert(memcmp(sec, rec, 73) == 0);\n\
                 uint8_t sxs[3] = { xs_s[0], xs_s[2], xs_s[3] };\n\
                 uint8_t ssh[3 * 73], shh[3 * 32];\n\
                 memcpy(ssh, sh, 73); memcpy(ssh + 73, sh + 2 * 73, 73); memcpy(ssh + 146, sh + 3 * 73, 73);\n\
                 memcpy(shh, hh_s, 32); memcpy(shh + 32, hh_s + 2 * 32, 32); memcpy(shh + 64, hh_s + 3 * 32, 32);\n\
                 assert(bb_shamir_reconstruct_gf256(sxs, ssh, shh, 3, 5, 73, rec) == 1);\n\
                 assert(memcmp(sec, rec, 73) == 0);\n\
                 sh[0] ^= 0xFFu;\n\
                 assert(bb_shamir_reconstruct_gf256(xs_s, sh, hh_s, 3, 5, 73, rec) == 0);\n\
                 sh[0] ^= 0xFFu; xs_s[0] = 99u;\n\
                 assert(bb_shamir_reconstruct_gf256(xs_s, sh, hh_s, 3, 5, 73, rec) == 0);\n",
        );
    }
    t.push_str("    printf(\"BLOOD_BOOST_RT_TEST_OK|caps=0x%X\\n\", (unsigned)caps);\n    return 0;\n}\n");
    t
}

fn build_scripts(with_itsec: bool) -> (String, String) {
    let def_msvc = if with_itsec { "/DBB_WITH_ITSEC " } else { "" };
    let def_cc = if with_itsec { "-DBB_WITH_ITSEC " } else { "" };
    let win_clang_libs = if with_itsec { " -lbcrypt" } else { "" };
    let ps1 = format!(
        "$ErrorActionPreference = 'Stop'\n\
         if (Get-Command clang -ErrorAction SilentlyContinue) {{\n\
             clang -Wall -Wextra -Werror -O3 -std=c11 {def_cc}-shared blood_boost_rt.c{win_clang_libs} -o blood_boost_rt.dll\n\
             clang -Wall -Wextra -Werror -O3 -std=c11 {def_cc}blood_boost_rt.c test_blood_boost_rt.c{win_clang_libs} -o test_blood_boost_rt.exe\n\
         }} else {{\n\
             if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {{\n\
                 $vswhere = Join-Path ${{env:ProgramFiles(x86)}} 'Microsoft Visual Studio\\Installer\\vswhere.exe'\n\
                 if (-not (Test-Path $vswhere)) {{ throw 'Neither clang nor MSVC Build Tools found' }}\n\
                 $vp = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1).Trim()\n\
                 $vc = Join-Path $vp 'VC\\Auxiliary\\Build\\vcvars64.bat'\n\
                 cmd.exe /c \"call `\"$vc`\" >nul && cl.exe /nologo /W4 /WX /O2 /std:c11 {def_msvc}/DBB_BUILD_DLL /LD blood_boost_rt.c /Fe:blood_boost_rt.dll && cl.exe /nologo /W4 /WX /O2 /std:c11 {def_msvc}blood_boost_rt.c test_blood_boost_rt.c /Fe:test_blood_boost_rt.exe\"\n\
                 if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}\n\
             }} else {{\n\
                 cl.exe /nologo /W4 /WX /O2 /std:c11 {def_msvc}/DBB_BUILD_DLL /LD blood_boost_rt.c /Fe:blood_boost_rt.dll\n\
                 cl.exe /nologo /W4 /WX /O2 /std:c11 {def_msvc}blood_boost_rt.c test_blood_boost_rt.c /Fe:test_blood_boost_rt.exe\n\
             }}\n\
         }}\n\
         .\\test_blood_boost_rt.exe\n"
    );
    let sh = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         CC=\"${{CC:-clang}}\"\n\
         if [[ \"$(uname -s)\" == \"Darwin\" ]]; then\n\
           \"$CC\" -Wall -Wextra -Werror -O3 -std=c11 {def_cc}-fPIC -dynamiclib blood_boost_rt.c -lm -o libblood_boost_rt.dylib\n\
         else\n\
           \"$CC\" -Wall -Wextra -Werror -O3 -std=c11 {def_cc}-fPIC -shared blood_boost_rt.c -lm -o libblood_boost_rt.so\n\
         fi\n\
         \"$CC\" -Wall -Wextra -Werror -O3 -std=c11 {def_cc}blood_boost_rt.c test_blood_boost_rt.c -lm -o test_blood_boost_rt\n\
         ./test_blood_boost_rt\n"
    );
    (ps1, sh)
}

/// Exports the zero-dependency C-ABI SIMD (+ optional IT-Sec) runtime package for Blood FFI.
pub fn export_blood_ffi_package(out_dir: &Path, with_itsec: bool) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create dir {}: {e}", out_dir.display()))?;
    let mut c_src = String::from(C_CORE_BODY);
    if with_itsec {
        c_src.push_str(C_ITSEC_BODY);
    }
    let (ps1, sh) = build_scripts(with_itsec);
    fs::write(out_dir.join("blood_boost_rt.h"), build_header(with_itsec)).map_err(|e| format!("write header: {e}"))?;
    fs::write(out_dir.join("blood_boost_rt.c"), c_src).map_err(|e| format!("write c: {e}"))?;
    fs::write(out_dir.join("blood_boost_rt.blood"), build_blood_bindings(with_itsec)).map_err(|e| format!("write blood: {e}"))?;
    fs::write(out_dir.join("package.blood"), PACKAGE_BLOOD).map_err(|e| format!("write package.blood: {e}"))?;
    fs::write(out_dir.join("test_blood_boost_rt.c"), build_test_c(with_itsec)).map_err(|e| format!("write test: {e}"))?;
    fs::write(out_dir.join("build_ffi.ps1"), ps1).map_err(|e| format!("write build_ffi.ps1: {e}"))?;
    fs::write(out_dir.join("build_ffi.sh"), sh).map_err(|e| format!("write build_ffi.sh: {e}"))?;
    Ok(out_dir.to_string_lossy().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_ffi_plain_and_itsec_emit_expected_files() {
        let base = std::env::temp_dir().join(format!("bb_ffi_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let d_pl = base.join("plain");
        let d_sec = base.join("itsec");
        export_blood_ffi_package(&d_pl, false).expect("plain");
        export_blood_ffi_package(&d_sec, true).expect("itsec");
        let h_pl = fs::read_to_string(d_pl.join("blood_boost_rt.h")).expect("h pl");
        let h_sec = fs::read_to_string(d_sec.join("blood_boost_rt.h")).expect("h sec");
        let c_sec = fs::read_to_string(d_sec.join("blood_boost_rt.c")).expect("c sec");
        let b_sec = fs::read_to_string(d_sec.join("blood_boost_rt.blood")).expect("b sec");
        let ps1 = fs::read_to_string(d_sec.join("build_ffi.ps1")).expect("ps1");
        assert!(!h_pl.contains("bb_shamir_split_gf256"));
        assert!(h_pl.contains("BB_CAP_POPCNT") && h_pl.contains("bb_baltrit_dot_raw"));
        assert!(h_sec.contains("bb_shamir_split_gf256") && h_sec.contains("bb_gf128_mul_raw"));
        assert!(c_sec.contains("BB_TARGET_AVX2_FMA") && c_sec.contains("bb_ghash_feed_pclmul") && c_sec.contains("bb_sum2_f64_avx2") && c_sec.contains("bb_baltrit_gemv_popcnt"));
        assert!(!ps1.contains("/arch:AVX2"), "build_ffi.ps1 must stay baseline x64 portable");
        assert!(b_sec.contains("bb_fastmod_u32_rem_raw") && b_sec.contains("bb_baltrit_dot_raw") && b_sec.contains("bb_baltrit_gemv_w158a8") && b_sec.contains("bb_goldilocks_mul") && b_sec.contains("bb_poly4_snake_enc16") && b_sec.contains("bb_gf128_mul_raw") && b_sec.contains("bb_shamir_reconstruct_gf256"));
        assert!(d_sec.join("package.blood").is_file());
        let _ = fs::remove_dir_all(&base);
    }
}

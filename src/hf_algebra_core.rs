//! Stage M1: Discrete & Silicon Algebra Core (`hf_algebra_core`).
//!
//! Pure zero-dependency leaf (`fan_out = 0`, `cycles = 0`, zero external crates,
//! zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`):
//! 1. Division-free Barrett/Granlund-Montgomery `BarrettDivU32` + rANS reciprocal tables.
//! 2. Exact Goldilocks-prime NTT (`p = 2^64 - 2^32 + 1`, primitive root `g = 7`).
//! 3. `GF(2^8)` Rijndael field (`0x11B`) with AVX2 `vpshufb` 4-bit split LUT +
//!    Cauchy Reed-Solomon MDS erasure coding.
//! 4. AVX2 `vpmovmskb` 64x8 bit-plane transpose + `vpshufb` 32-lane `Poly4` decoders.
//! 5. SIMD Tropical Min-Plus semiring `(R U {+inf}, min, +)` GEMM & APSP.

pub const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;
pub const GOLDILOCKS_G: u64 = 7;

// ============================================================================
// 1. Division-Free Barrett / Granlund-Montgomery U32 Reciprocal Division
// ============================================================================

/// Exact division-free `u32` quotient & remainder for any `d >= 1` and all `n: u32`.
/// Uses `q = ((n as u64 * m) >> (32 + sh))` (with power-of-2 fast path).
#[derive(Clone, Copy, Debug)]
pub struct BarrettDivU32 {
    pub d: u32,
    pub m: u64,
    pub shift: u32,
}

impl BarrettDivU32 {
    #[inline]
    pub const fn new(divisor: u32) -> Self {
        let d = if divisor == 0 { 1 } else { divisor };
        if d == 1 {
            return Self { d: 1, m: 1, shift: 0 };
        }
        if d.is_power_of_two() {
            return Self { d, m: 0, shift: d.trailing_zeros() };
        }
        let sh = 32 - (d - 1).leading_zeros(); // ceil(log2(d))
        let num = (1u128 << (32 + sh)) + (d as u128 - 1);
        let m = (num / (d as u128)) as u64;
        Self { d, m, shift: 32 + sh }
    }

    /// Exact `(n / d, n % d)` for all `n: u32` with zero hardware `DIV` instructions.
    #[inline(always)]
    pub const fn div_rem(self, n: u32) -> (u32, u32) {
        if self.d == 1 {
            return (n, 0);
        }
        if self.m == 0 {
            let q = n >> self.shift;
            let r = n & (self.d - 1);
            return (q, r);
        }
        let q = (((n as u128) * (self.m as u128)) >> self.shift) as u32;
        let r = n.wrapping_sub(q.wrapping_mul(self.d));
        (q, r)
    }
}

/// Precomputes 256 division-free reciprocals for a normalized rANS frequency table.
pub fn rans_build_rcp_table(norm: &[u16; 256]) -> [BarrettDivU32; 256] {
    let mut out = [BarrettDivU32::new(1); 256];
    let mut i = 0usize;
    while i < 256 {
        let f = norm[i] as u32;
        if f > 0 {
            out[i] = BarrettDivU32::new(f);
        }
        i += 1;
    }
    out
}

// ============================================================================
// 2. Exact Goldilocks-Prime NTT (p = 2^64 - 2^32 + 1)
// ============================================================================

#[inline(always)]
pub fn goldilocks_add(a: u64, b: u64) -> u64 {
    let (s, carry) = a.overflowing_add(b);
    let r = if carry { s.wrapping_add(0xFFFF_FFFF) } else { s };
    if r >= GOLDILOCKS_P { r - GOLDILOCKS_P } else { r }
}

#[inline(always)]
pub fn goldilocks_sub(a: u64, b: u64) -> u64 {
    let (d, borrow) = a.overflowing_sub(b);
    if borrow { d.wrapping_sub(0xFFFF_FFFF) } else { d }
}

#[inline(always)]
pub fn goldilocks_reduce_u128(x: u128) -> u64 {
    let x_lo = x as u64;
    let x_hi = (x >> 64) as u64;
    let x_hi_hi = x_hi >> 32;
    let x_hi_lo = x_hi & 0xFFFF_FFFF;
    let (t0, borrow) = x_lo.overflowing_sub(x_hi_hi);
    let t0 = if borrow { t0.wrapping_sub(0xFFFF_FFFF) } else { t0 };
    let t1 = x_hi_lo.wrapping_mul(0xFFFF_FFFF);
    let (res, carry) = t0.overflowing_add(t1);
    let res = if carry { res.wrapping_add(0xFFFF_FFFF) } else { res };
    if res >= GOLDILOCKS_P { res - GOLDILOCKS_P } else { res }
}

#[inline(always)]
pub fn goldilocks_mul(a: u64, b: u64) -> u64 {
    goldilocks_reduce_u128((a as u128) * (b as u128))
}

pub fn goldilocks_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    base %= GOLDILOCKS_P;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = goldilocks_mul(acc, base);
        }
        base = goldilocks_mul(base, base);
        exp >>= 1;
    }
    acc
}

#[inline]
pub fn goldilocks_inv(a: u64) -> u64 {
    if a == 0 { 0 } else { goldilocks_pow(a, GOLDILOCKS_P - 2) }
}

fn bit_reverse_permute(a: &mut [u64]) {
    let n = a.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
}

/// In-place Cooley-Tukey radix-2 forward NTT over Goldilocks prime (`a.len()` must be power of 2).
pub fn ntt_forward_u64(a: &mut [u64]) {
    let n = a.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    bit_reverse_permute(a);
    let mut len = 2usize;
    while len <= n {
        let wlen = goldilocks_pow(GOLDILOCKS_G, (GOLDILOCKS_P - 1) / (len as u64));
        let half = len >> 1;
        let mut i = 0usize;
        while i < n {
            let mut w = 1u64;
            for j in 0..half {
                let u = a[i + j];
                let v = goldilocks_mul(a[i + j + half], w);
                a[i + j] = goldilocks_add(u, v);
                a[i + j + half] = goldilocks_sub(u, v);
                w = goldilocks_mul(w, wlen);
            }
            i += len;
        }
        len <<= 1;
    }
}

/// In-place inverse NTT over Goldilocks prime (`a.len()` must be power of 2).
pub fn ntt_inverse_u64(a: &mut [u64]) {
    let n = a.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    bit_reverse_permute(a);
    let mut len = 2usize;
    while len <= n {
        let wlen = goldilocks_inv(goldilocks_pow(GOLDILOCKS_G, (GOLDILOCKS_P - 1) / (len as u64)));
        let half = len >> 1;
        let mut i = 0usize;
        while i < n {
            let mut w = 1u64;
            for j in 0..half {
                let u = a[i + j];
                let v = goldilocks_mul(a[i + j + half], w);
                a[i + j] = goldilocks_add(u, v);
                a[i + j + half] = goldilocks_sub(u, v);
                w = goldilocks_mul(w, wlen);
            }
            i += len;
        }
        len <<= 1;
    }
    let inv_n = goldilocks_inv(n as u64);
    for x in a.iter_mut() {
        *x = goldilocks_mul(*x, inv_n);
    }
}

/// Exact `O(N log N)` polynomial convolution modulo `GOLDILOCKS_P`.
pub fn ntt_convolve_u64(a: &[u64], b: &[u64]) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let out_len = a.len() + b.len() - 1;
    let n = out_len.next_power_of_two();
    let mut fa = vec![0u64; n];
    let mut fb = vec![0u64; n];
    for (dst, &v) in fa.iter_mut().zip(a.iter()) { *dst = v % GOLDILOCKS_P; }
    for (dst, &v) in fb.iter_mut().zip(b.iter()) { *dst = v % GOLDILOCKS_P; }
    ntt_forward_u64(&mut fa);
    ntt_forward_u64(&mut fb);
    for i in 0..n {
        fa[i] = goldilocks_mul(fa[i], fb[i]);
    }
    ntt_inverse_u64(&mut fa);
    fa.truncate(out_len);
    fa
}

// ============================================================================
// 3. GF(2^8) Rijndael Field + AVX2 vpshufb Split-LUT + Reed-Solomon MDS
// ============================================================================

#[inline(always)]
pub const fn gf256_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    let mut i = 0;
    while i < 8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        let hi = a & 0x80;
        a <<= 1;
        if hi != 0 {
            a ^= 0x1B;
        }
        b >>= 1;
        i += 1;
    }
    p
}

pub const fn gf256_pow(mut base: u8, mut exp: u32) -> u8 {
    let mut acc = 1u8;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = gf256_mul(acc, base);
        }
        base = gf256_mul(base, base);
        exp >>= 1;
    }
    acc
}

#[inline(always)]
pub const fn gf256_inv(a: u8) -> u8 {
    if a == 0 { 0 } else { gf256_pow(a, 254) }
}

/// Computes `dst[i] ^= gf256_mul(src[i], coeff)` using AVX2 `vpshufb` 4-bit split tables.
pub fn gf256_mul_slice_acc(dst: &mut [u8], src: &[u8], coeff: u8) {
    let n = dst.len().min(src.len());
    if coeff == 0 || n == 0 {
        return;
    }
    if coeff == 1 {
        for i in 0..n { dst[i] ^= src[i]; }
        return;
    }
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    for x in 0..16usize {
        lo[x] = gf256_mul(x as u8, coeff);
        hi[x] = gf256_mul((x as u8) << 4, coeff);
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && n >= 32 {
        // SAFETY: Runtime check verified AVX2; loop guard `i + 32 <= n` keeps all loads/stores in bounds.
        unsafe { gf256_mul_acc_avx2(&mut dst[..n], &src[..n], &lo, &hi); }
        return;
    }
    for i in 0..n {
        let v = src[i];
        dst[i] ^= lo[(v & 0x0F) as usize] ^ hi[(v >> 4) as usize];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gf256_mul_acc_avx2(dst: &mut [u8], src: &[u8], lo: &[u8; 16], hi: &[u8; 16]) {
    use core::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let vlo128 = _mm_loadu_si128(lo.as_ptr() as *const __m128i);
    let vhi128 = _mm_loadu_si128(hi.as_ptr() as *const __m128i);
    let lut_lo = _mm256_broadcastsi128_si256(vlo128);
    let lut_hi = _mm256_broadcastsi128_si256(vhi128);
    let mask0f = _mm256_set1_epi8(0x0F);
    let mut i = 0usize;
    while i + 32 <= n {
        let x = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
        let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
        let x_lo = _mm256_and_si256(x, mask0f);
        let x_hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask0f);
        let p = _mm256_xor_si256(_mm256_shuffle_epi8(lut_lo, x_lo), _mm256_shuffle_epi8(lut_hi, x_hi));
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, _mm256_xor_si256(d, p));
        i += 32;
    }
    while i < n {
        let v = src[i];
        dst[i] ^= lo[(v & 0x0F) as usize] ^ hi[(v >> 4) as usize];
        i += 1;
    }
}

fn rs_build_encoding_matrix(data_count: usize, total_count: usize) -> Vec<u8> {
    let mut mat = vec![0u8; total_count * data_count];
    for r in 0..data_count {
        mat[r * data_count + r] = 1;
    }
    for r in data_count..total_count {
        for c in 0..data_count {
            // Cauchy entry 1 / (x_r ^ y_c) over GF(2^8), distinct row/col coordinates
            let denom = (r as u8) ^ (c as u8);
            mat[r * data_count + c] = gf256_inv(denom);
        }
    }
    mat
}

fn gf256_invert_square(mat: &[u8], k: usize) -> Result<Vec<u8>, String> {
    let mut a = mat.to_vec();
    let mut inv = vec![0u8; k * k];
    for i in 0..k { inv[i * k + i] = 1; }
    for col in 0..k {
        let mut piv = col;
        while piv < k && a[piv * k + col] == 0 { piv += 1; }
        if piv == k {
            return Err("GF(2^8) matrix singular".into());
        }
        if piv != col {
            for j in 0..k {
                a.swap(col * k + j, piv * k + j);
                inv.swap(col * k + j, piv * k + j);
            }
        }
        let s = gf256_inv(a[col * k + col]);
        for j in 0..k {
            a[col * k + j] = gf256_mul(a[col * k + j], s);
            inv[col * k + j] = gf256_mul(inv[col * k + j], s);
        }
        for r in 0..k {
            if r == col { continue; }
            let f = a[r * k + col];
            if f == 0 { continue; }
            for j in 0..k {
                a[r * k + j] ^= gf256_mul(f, a[col * k + j]);
                inv[r * k + j] ^= gf256_mul(f, inv[col * k + j]);
            }
        }
    }
    Ok(inv)
}

/// Generates `parity_count` Reed-Solomon MDS parity shards over `GF(2^8)` from equal-length data shards.
pub fn rs_encode_parity_shards(data_shards: &[&[u8]], parity_count: usize) -> Vec<Vec<u8>> {
    let k = data_shards.len();
    if k == 0 || parity_count == 0 || k + parity_count > 255 {
        return Vec::new();
    }
    let len = data_shards[0].len();
    if data_shards.iter().any(|s| s.len() != len) {
        return Vec::new();
    }
    let enc = rs_build_encoding_matrix(k, k + parity_count);
    let mut parities = Vec::with_capacity(parity_count);
    for p in 0..parity_count {
        let mut out = vec![0u8; len];
        let row = (k + p) * k;
        for c in 0..k {
            gf256_mul_slice_acc(&mut out, data_shards[c], enc[row + c]);
        }
        parities.push(out);
    }
    parities
}

/// Recovers any missing shards (up to `parity_count` erasures) in place using `GF(2^8)` Cauchy inversion.
pub fn rs_recover_shards(shards: &mut [Option<Vec<u8>>], data_count: usize) -> Result<(), String> {
    let total = shards.len();
    if data_count == 0 || total < data_count || total > 255 {
        return Err("invalid Reed-Solomon shard geometry".into());
    }
    let mut present: Vec<usize> = Vec::with_capacity(data_count);
    let mut shard_len: Option<usize> = None;
    for (i, sh) in shards.iter().enumerate() {
        if let Some(v) = sh {
            if let Some(expected) = shard_len {
                if v.len() != expected {
                    return Err("mismatched Reed-Solomon shard lengths".into());
                }
            } else {
                shard_len = Some(v.len());
            }
            if present.len() < data_count {
                present.push(i);
            }
        }
    }
    let shard_len = shard_len.unwrap_or(0);
    if present.len() < data_count {
        return Err(format!("not enough shards: have {}, need {}", present.len(), data_count));
    }
    if shards.iter().all(|s| s.is_some()) {
        return Ok(());
    }
    let enc = rs_build_encoding_matrix(data_count, total);
    let mut sub = vec![0u8; data_count * data_count];
    for (r, &si) in present.iter().enumerate() {
        sub[r * data_count..(r + 1) * data_count]
            .copy_from_slice(&enc[si * data_count..(si + 1) * data_count]);
    }
    let inv = gf256_invert_square(&sub, data_count)?;
    // Reconstruct missing data shards
    let mut recovered_data: Vec<Option<Vec<u8>>> = vec![None; data_count];
    for d in 0..data_count {
        if shards[d].is_none() {
            let mut buf = vec![0u8; shard_len];
            for (c, &si) in present.iter().enumerate() {
                if let Some(ref src) = shards[si] {
                    gf256_mul_slice_acc(&mut buf, src, inv[d * data_count + c]);
                }
            }
            recovered_data[d] = Some(buf);
        }
    }
    for d in 0..data_count {
        if let Some(buf) = recovered_data[d].take() {
            shards[d] = Some(buf);
        }
    }
    // Reconstruct missing parity shards if any
    for p in data_count..total {
        if shards[p].is_none() {
            let mut buf = vec![0u8; shard_len];
            for c in 0..data_count {
                if let Some(ref src) = shards[c] {
                    gf256_mul_slice_acc(&mut buf, src, enc[p * data_count + c]);
                }
            }
            shards[p] = Some(buf);
        }
    }
    Ok(())
}

// ============================================================================
// 4. AVX2 64x8 Bit-Plane Transpose & vpshufb Poly4 32-Lane Decoders
// ============================================================================

/// Transposes 64 signed bytes into 8 bit-planes `[u64; 8]` (bit `k` of plane `b` is bit `b` of `src[k]`).
pub fn transpose_64x8_bits(src: &[i8; 64]) -> [u64; 8] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime check verified AVX2; `src` has exact length 64.
        return unsafe { transpose_64x8_bits_avx2(src) };
    }
    transpose_64x8_bits_scalar(src)
}

#[inline]
pub fn transpose_64x8_bits_scalar(src: &[i8; 64]) -> [u64; 8] {
    let mut planes = [0u64; 8];
    for (k, &vx) in src.iter().enumerate() {
        let u = vx as u8;
        let bit = 1u64 << k;
        for (b, slot) in planes.iter_mut().enumerate() {
            if ((u >> b) & 1) != 0 {
                *slot |= bit;
            }
        }
    }
    planes
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn transpose_64x8_bits_avx2(src: &[i8; 64]) -> [u64; 8] {
    use core::arch::x86_64::*;
    let mut lo = _mm256_loadu_si256(src.as_ptr() as *const __m256i);
    let mut hi = _mm256_loadu_si256(src.as_ptr().add(32) as *const __m256i);
    let mut planes = [0u64; 8];
    for b in (0..8usize).rev() {
        let ml = _mm256_movemask_epi8(lo) as u32 as u64;
        let mh = _mm256_movemask_epi8(hi) as u32 as u64;
        planes[b] = ml | (mh << 32);
        lo = _mm256_add_epi8(lo, lo);
        hi = _mm256_add_epi8(hi, hi);
    }
    planes
}

const POLY4_CHEB_DEC_LUT: [u8; 16] = [
    0x00, 0x01, 0x05, 0x04, 0x02, 0x06, 0x0A, 0x09,
    0x08, 0x03, 0x07, 0x0B, 0x0F, 0x0E, 0x0D, 0x0C,
];

const POLY4_SNAKE_DEC_LUT: [u8; 16] = [
    0x00, 0x04, 0x05, 0x01, 0x02, 0x06, 0x0A, 0x09,
    0x08, 0x0C, 0x0D, 0x0E, 0x0F, 0x0B, 0x07, 0x03,
];

fn poly4_dec_nibbles_lut(src: &[u8], dst: &mut [u8], lut: &[u8; 16]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && n >= 32 {
        // SAFETY: Runtime check verified AVX2; loop guard `i + 32 <= n` keeps access in bounds.
        unsafe { poly4_dec_nibbles_avx2_inner(&src[..n], &mut dst[..n], lut); }
        return;
    }
    for i in 0..n {
        dst[i] = lut[(src[i] & 0x0F) as usize];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn poly4_dec_nibbles_avx2_inner(src: &[u8], dst: &mut [u8], lut: &[u8; 16]) {
    use core::arch::x86_64::*;
    let n = src.len().min(dst.len());
    let l128 = _mm_loadu_si128(lut.as_ptr() as *const __m128i);
    let vlut = _mm256_broadcastsi128_si256(l128);
    let mask = _mm256_set1_epi8(0x0F);
    let mut i = 0usize;
    while i + 32 <= n {
        let v = _mm256_and_si256(_mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i), mask);
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, _mm256_shuffle_epi8(vlut, v));
        i += 32;
    }
    while i < n {
        dst[i] = lut[(src[i] & 0x0F) as usize];
        i += 1;
    }
}

const POLY4_SNAKE_ENC_LUT: [u8; 16] = [
    0x00, 0x03, 0x04, 0x0F, 0x01, 0x02, 0x05, 0x0E,
    0x08, 0x07, 0x06, 0x0D, 0x09, 0x0A, 0x0B, 0x0C,
];

fn poly4_packed_bytes_lut(src: &[u8], dst: &mut [u8], lut: &[u8; 16]) {
    let n = src.len().min(dst.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && n >= 32 {
        // SAFETY: Runtime check verified AVX2; loop guard `i + 32 <= n` keeps access in bounds.
        unsafe { poly4_packed_bytes_avx2_inner(&src[..n], &mut dst[..n], lut); }
        return;
    }
    for (d, &b) in dst.iter_mut().zip(src.iter()).take(n) {
        *d = (lut[((b >> 4) & 0x0F) as usize] << 4) | lut[(b & 0x0F) as usize];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn poly4_packed_bytes_avx2_inner(src: &[u8], dst: &mut [u8], lut: &[u8; 16]) {
    use core::arch::x86_64::*;
    let n = src.len().min(dst.len());
    let l128 = _mm_loadu_si128(lut.as_ptr() as *const __m128i);
    let vlut = _mm256_broadcastsi128_si256(l128);
    let mask = _mm256_set1_epi8(0x0F);
    let mut i = 0usize;
    while i + 32 <= n {
        let raw = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
        let lo = _mm256_and_si256(raw, mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask);
        let lo_out = _mm256_shuffle_epi8(vlut, lo);
        let hi_out = _mm256_andnot_si256(mask, _mm256_slli_epi16(_mm256_shuffle_epi8(vlut, hi), 4));
        _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, _mm256_or_si256(lo_out, hi_out));
        i += 32;
    }
    while i < n {
        let b = src[i];
        dst[i] = (lut[((b >> 4) & 0x0F) as usize] << 4) | lut[(b & 0x0F) as usize];
        i += 1;
    }
}

/// 32-lane AVX2 `vpshufb` encoder for packed 2x4-bit Hamiltonian Snake-Chebyshev bytes (64 nibbles/iter).
pub fn poly4_snake_enc_packed_bytes_avx2(src: &[u8], dst: &mut [u8]) {
    poly4_packed_bytes_lut(src, dst, &POLY4_SNAKE_ENC_LUT);
}

/// 32-lane AVX2 `vpshufb` decoder for packed 2x4-bit Hamiltonian Snake-Chebyshev bytes (64 nibbles/iter).
pub fn poly4_snake_dec_packed_bytes_avx2(src: &[u8], dst: &mut [u8]) {
    poly4_packed_bytes_lut(src, dst, &POLY4_SNAKE_DEC_LUT);
}

/// 32-lane AVX2 `vpshufb` decoder for packed 4-bit Chebyshev codes (`src[i] & 0xF -> (a<<2)|b`).
pub fn poly4_cheb_dec_nibbles_avx2(src: &[u8], dst: &mut [u8]) {
    poly4_dec_nibbles_lut(src, dst, &POLY4_CHEB_DEC_LUT);
}

/// 32-lane AVX2 `vpshufb` decoder for packed 4-bit Hamiltonian Snake-Chebyshev codes.
pub fn poly4_snake_dec_nibbles_avx2(src: &[u8], dst: &mut [u8]) {
    poly4_dec_nibbles_lut(src, dst, &POLY4_SNAKE_DEC_LUT);
}

// ============================================================================
// 5. SIMD Tropical Min-Plus Semiring (R U {+inf}, min, +)
// ============================================================================

/// Computes `C[i,j] = min(C[i,j], min_p (A[i,p] + B[p,j]))` in AVX2 8-wide lanes.
pub fn tropical_min_plus_gemm_f32(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && n >= 8 {
        // SAFETY: Runtime check verified AVX2; slice bounds checked via `m, k, n`.
        unsafe { tropical_gemm_avx2(a, b, c, m, k, n); }
        return;
    }
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            if !aip.is_finite() { continue; }
            for j in 0..n {
                let cand = aip + b[p * n + j];
                if cand < c[i * n + j] { c[i * n + j] = cand; }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tropical_gemm_avx2(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    use core::arch::x86_64::*;
    if a.len() < m * k || b.len() < k * n || c.len() < m * n {
        return;
    }
    for i in 0..m {
        let c_row = i * n;
        for p in 0..k {
            let aip = a[i * k + p];
            if !aip.is_finite() { continue; }
            let va = _mm256_set1_ps(aip);
            let b_row = p * n;
            let mut j = 0usize;
            while j + 8 <= n {
                let vc = _mm256_loadu_ps(c.as_ptr().add(c_row + j));
                let vb = _mm256_loadu_ps(b.as_ptr().add(b_row + j));
                let vm = _mm256_min_ps(vc, _mm256_add_ps(va, vb));
                _mm256_storeu_ps(c.as_mut_ptr().add(c_row + j), vm);
                j += 8;
            }
            while j < n {
                let cand = aip + b[b_row + j];
                if cand < c[c_row + j] { c[c_row + j] = cand; }
                j += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tropical_apsp_row_avx2(row_i: &mut [f32], row_p: &[f32], dip: f32, n: usize) {
    use core::arch::x86_64::*;
    let vd = _mm256_set1_ps(dip);
    let mut j = 0usize;
    while j + 8 <= n {
        let vc = _mm256_loadu_ps(row_i.as_ptr().add(j));
        let vp = _mm256_loadu_ps(row_p.as_ptr().add(j));
        _mm256_storeu_ps(row_i.as_mut_ptr().add(j), _mm256_min_ps(vc, _mm256_add_ps(vd, vp)));
        j += 8;
    }
    while j < n {
        let cand = dip + row_p[j];
        if cand < row_i[j] { row_i[j] = cand; }
        j += 1;
    }
}

/// Computes all-pairs shortest paths via tropical min-plus closure (Floyd-Warshall with AVX2 row sweep).
pub fn tropical_apsp_f32(dist: &mut [f32], n: usize) {
    if dist.len() < n * n { return; }
    let mut row_p = vec![0.0_f32; n];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && n >= 8;
    for p in 0..n {
        row_p.copy_from_slice(&dist[p * n..(p + 1) * n]);
        for i in 0..n {
            let dip = dist[i * n + p];
            if !dip.is_finite() { continue; }
            let row_i = &mut dist[i * n..(i + 1) * n];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: `avx2` verified at runtime above; `row_i` and `row_p` both have length `n`.
                unsafe { tropical_apsp_row_avx2(row_i, &row_p, dip, n); }
                continue;
            }
            for j in 0..n {
                let cand = dip + row_p[j];
                if cand < row_i[j] { row_i[j] = cand; }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barrett_div_u32_matches_exact_hw_div_all_small_and_extremes() {
        let test_ns = [0u32, 1, 2, 3, 7, 255, 4095, 4096, 65_536, 1_000_003, u32::MAX - 1, u32::MAX];
        for d in 1u32..=512 {
            let bd = BarrettDivU32::new(d);
            for &n in &test_ns {
                assert_eq!(bd.div_rem(n), (n / d, n % d), "d={} n={}", d, n);
            }
            for k in [0u32, 1, 2, 1000] {
                let n = k.saturating_mul(d).saturating_sub(1);
                assert_eq!(bd.div_rem(n), (n / d, n % d), "edge d={} n={}", d, n);
            }
        }
    }

    #[test]
    fn goldilocks_ntt_convolve_matches_schoolbook() {
        let a: Vec<u64> = (0..17).map(|i| (i * 123_456_789 + 7) % GOLDILOCKS_P).collect();
        let b: Vec<u64> = (0..13).map(|i| (i * 987_654_321 + 3) % GOLDILOCKS_P).collect();
        let mut ref_c = vec![0u64; a.len() + b.len() - 1];
        for (i, &av) in a.iter().enumerate() {
            for (j, &bv) in b.iter().enumerate() {
                ref_c[i + j] = goldilocks_add(ref_c[i + j], goldilocks_mul(av, bv));
            }
        }
        let ntt_c = ntt_convolve_u64(&a, &b);
        assert_eq!(ntt_c, ref_c);
    }

    #[test]
    fn gf256_reed_solomon_recovers_any_missing_shards() {
        let d0: Vec<u8> = (0..1031).map(|i| (i * 37 + 11) as u8).collect();
        let d1: Vec<u8> = (0..1031).map(|i| (i * 73 + 5) as u8).collect();
        let d2: Vec<u8> = (0..1031).map(|i| (i * 13 + 99) as u8).collect();
        let d3: Vec<u8> = (0..1031).map(|i| (i * 199 + 1) as u8).collect();
        let data = [d0.as_slice(), d1.as_slice(), d2.as_slice(), d3.as_slice()];
        let par = rs_encode_parity_shards(&data, 2);
        let mut shards: Vec<Option<Vec<u8>>> = vec![
            None, Some(d1.clone()), None, Some(d3.clone()),
            Some(par[0].clone()), Some(par[1].clone()),
        ];
        rs_recover_shards(&mut shards, 4).expect("rs recover");
        assert_eq!(shards[0].as_deref(), Some(d0.as_slice()));
        assert_eq!(shards[2].as_deref(), Some(d2.as_slice()));
    }

    #[test]
    fn transpose_64x8_and_poly4_lut_match_scalar() {
        let mut src = [0i8; 64];
        for (i, s) in src.iter_mut().enumerate() {
            *s = ((i as i32 * 29 - 90) % 127) as i8;
        }
        assert_eq!(transpose_64x8_bits(&src), transpose_64x8_bits_scalar(&src));

        let codes: Vec<u8> = (0..96).map(|i| (i & 15) as u8).collect();
        let mut cheb = vec![0u8; 96];
        let mut snake = vec![0u8; 96];
        poly4_cheb_dec_nibbles_avx2(&codes, &mut cheb);
        poly4_snake_dec_nibbles_avx2(&codes, &mut snake);
        for i in 0..96 {
            assert_eq!(cheb[i], POLY4_CHEB_DEC_LUT[i & 15]);
            assert_eq!(snake[i], POLY4_SNAKE_DEC_LUT[i & 15]);
        }
        // Check Hamiltonian Snake property: L1(dec(n), dec(n+1)) == 1 for all n in 0..14
        for n in 0..15 {
            let (a0, b0) = ((snake[n] >> 2) as i32, (snake[n] & 3) as i32);
            let (a1, b1) = ((snake[n + 1] >> 2) as i32, (snake[n + 1] & 3) as i32);
            assert_eq!((a0 - a1).abs() + (b0 - b1).abs(), 1, "snake break at n={}", n);
        }

        // Packed-byte (2x4-bit) AVX2 Snake encode/decode exact parity across all 256 byte values
        let all256: Vec<u8> = (0..=255u8).collect();
        let mut enc256 = vec![0u8; 256];
        let mut dec256 = vec![0u8; 256];
        poly4_snake_enc_packed_bytes_avx2(&all256, &mut enc256);
        poly4_snake_dec_packed_bytes_avx2(&enc256, &mut dec256);
        assert_eq!(dec256, all256);
        for &b in &all256 {
            let el = crate::poly_swar::poly4_snake_enc16((b & 0x0F) as u64) as u8 & 0x0F;
            let eh = crate::poly_swar::poly4_snake_enc16(((b >> 4) & 0x0F) as u64) as u8 & 0x0F;
            assert_eq!(enc256[b as usize], (eh << 4) | el, "enc mismatch at byte {}", b);
        }
        let s96: Vec<u8> = (0..96u8).map(|i| i.wrapping_mul(37).wrapping_add(13)).collect();
        let mut e96 = vec![0u8; 96];
        let mut d96 = vec![0u8; 96];
        poly4_snake_enc_packed_bytes_avx2(&s96, &mut e96);
        poly4_snake_dec_packed_bytes_avx2(&e96, &mut d96);
        assert_eq!(d96, s96);
    }

    #[test]
    fn tropical_apsp_finds_exact_shortest_paths() {
        let inf = f32::INFINITY;
        let mut d = vec![
            0.0, 4.0, inf, 12.0,
            inf, 0.0, 3.0, inf,
            inf, inf, 0.0, 2.0,
            inf, inf, inf, 0.0,
        ];
        tropical_apsp_f32(&mut d, 4);
        assert!((d[3] - 9.0).abs() < 1e-6, "0->1->2->3 = 9, got {}", d[3]);
        assert!((d[2] - 7.0).abs() < 1e-6);

        let mut c = vec![inf; 16];
        let a = vec![0.0, 4.0, inf, inf, inf, 0.0, 3.0, inf, inf, inf, 0.0, 2.0, inf, inf, inf, 0.0];
        let b = a.clone();
        tropical_min_plus_gemm_f32(&a, &b, &mut c, 4, 4, 4);
        assert!((c[2] - 7.0).abs() < 1e-6);
    }
}

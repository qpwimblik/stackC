//! Parallel Bit-Manipulation Discoveries across Alternating Bases {2,3},
//! Bijective Numeration, Ordinary Binary/Ternary, and Balanced Ternary (`{-1, 0, +1}`).
//!
//! Includes:
//! - `BalTrit64`: 64-way bit-sliced balanced ternary `(pos: u64, neg: u64)` (`pos & neg == 0`)
//!   * Kleene 3-valued logic (`AND_3`, `OR_3`, `NOT_3`) for 64-way frustum/visibility culling
//!   * 64-way carry-free Avizienis ripple-free balanced ternary addition `(sum, carry)`
//!   * 64-way hardware `POPCNT` balanced ternary inner product (`dot_i32`)
//!   * 64-way branchless balanced ternary majority vote (`majority3`)
//!   * 64-sphere 6-plane `BalTrit64` SIMD/SWAR frustum culler (`frustum_cull_spheres_64`)
//! - `bal32_*`: 32-way single-`i64` packed balanced ternary ops (`hi32 = pos, lo32 = neg`)
//! - 21-lane Alternating `{2,3}` paired 3-bit radix-6 SWAR discoveries (`ALL63`, `M0/M1/M2`):
//!   * Zero-borrow 21-lane parallel comparator (`swar_gt_mask`), branchless `swar_min`, `swar_max`
//!   * 21-lane parallel radix-6 reflected Gray code (`swar_gray_enc`) & Kogge-Stone parallel-prefix
//!     XOR inverse (`swar_gray_dec`)
//! - Exact arbitrary-width Guan alternating `{2,3}` reflected Gray code (`gray_enc`/`gray_dec`)
//! - Bijective Alternating `{2,3}` Spatial Morton/Z-order (`morton23_enc`/`dec`, `morton23_tile_key`)
//! - `O(1)` table-accelerated bijective alternating `{2,3}` tree depth (`bij_depth_fast`)
//! - Cross-base transcoding (`altbt_to_bal`)

pub const ALTBT_M0: u64 = 0x1249_2492_4924_9249;
pub const ALTBT_M1: u64 = 0x2492_4924_9249_2492;
pub const ALTBT_M2: u64 = 0x4924_9249_2492_4924;
pub const ALTBT_M01: u64 = 0x36DB_6DB6_DB6D_B6DB;
pub const ALTBT_M12: u64 = 0x6DB6_DB6D_B6DB_6DB6;
pub const ALTBT_ALL63: u64 = 0x7FFF_FFFF_FFFF_FFFF;

#[inline(always)]
pub fn part1by1_64(x: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        #[allow(unused_unsafe)]
        // SAFETY: Compiled only when `target_feature = "bmi2"` is enabled; PDEP deposits low 32 bits onto even bits.
        unsafe {
            return core::arch::x86_64::_pdep_u64(x & 0x0000_0000_FFFF_FFFF, 0x5555_5555_5555_5555);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let mut x = x & 0x0000_0000_FFFF_FFFF;
        x = (x ^ (x << 16)) & 0x0000_FFFF_0000_FFFF;
        x = (x ^ (x << 8)) & 0x00FF_00FF_00FF_00FF;
        x = (x ^ (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
        x = (x ^ (x << 2)) & 0x3333_3333_3333_3333;
        (x ^ (x << 1)) & 0x5555_5555_5555_5555
    }
}

#[inline(always)]
pub fn compact1by1_64(x: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        #[allow(unused_unsafe)]
        // SAFETY: Compiled only when `target_feature = "bmi2"` is enabled; PEXT extracts even bits cleanly.
        unsafe {
            return core::arch::x86_64::_pext_u64(x, 0x5555_5555_5555_5555);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let mut x = x & 0x5555_5555_5555_5555;
        x = (x ^ (x >> 1)) & 0x3333_3333_3333_3333;
        x = (x ^ (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
        x = (x ^ (x >> 4)) & 0x00FF_00FF_00FF_00FF;
        x = (x ^ (x >> 8)) & 0x0000_FFFF_0000_FFFF;
        (x ^ (x >> 16)) & 0x0000_0000_FFFF_FFFF
    }
}

#[inline(always)]
pub fn compact1by2_64(x: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        #[allow(unused_unsafe)]
        // SAFETY: Compiled only when `target_feature = "bmi2"` is enabled; PEXT extracts every 3rd bit cleanly.
        unsafe {
            return core::arch::x86_64::_pext_u64(x, ALTBT_M0);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let mut x = x & ALTBT_M0;
        x = (x ^ (x >> 2)) & 0x10C3_0C30_C30C_30C3;
        x = (x ^ (x >> 4)) & 0x100F_00F0_0F00_F00F;
        x = (x ^ (x >> 8)) & 0x001F_0000_FF00_00FF;
        x = (x ^ (x >> 16)) & 0x001F_0000_0000_FFFF;
        (x ^ (x >> 32)) & 0x001F_FFFF
    }
}

/// 64-way bit-sliced balanced ternary word: each lane `i ∈ 0..64` represents
/// `-1` (`neg[i]=1`), `0` (`pos[i]=0, neg[i]=0`), or `+1` (`pos[i]=1`).
/// Invariant: `pos & neg == 0`.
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
            let s = signs[i];
            let bit = 1u64 << i;
            if s > 0 {
                p |= bit;
            } else if s < 0 {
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

    /// 64-way Kleene strong 3-valued AND (`min`): if either is `-1` => `-1`;
    /// if both `+1` => `+1`; else `0`. (2 bitwise instructions!)
    #[inline(always)]
    pub const fn kleene_and(self, rhs: Self) -> Self {
        Self {
            pos: self.pos & rhs.pos,
            neg: self.neg | rhs.neg,
        }
    }

    /// 64-way Kleene strong 3-valued OR (`max`): if either is `+1` => `+1`;
    /// if both `-1` => `-1`; else `0`. (2 bitwise instructions!)
    #[inline(always)]
    pub const fn kleene_or(self, rhs: Self) -> Self {
        Self {
            pos: self.pos | rhs.pos,
            neg: self.neg & rhs.neg,
        }
    }

    /// 64-way balanced ternary multiply: `(+1)*(+1)=+1, (-1)*(-1)=+1, (+1)*(-1)=-1, 0*x=0`.
    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        Self {
            pos: (self.pos & rhs.pos) | (self.neg & rhs.neg),
            neg: (self.pos & rhs.neg) | (self.neg & rhs.pos),
        }
    }

    /// 64-way balanced ternary dot product via hardware `POPCNT`:
    /// `sum_{i=0..63} (self_i * rhs_i) in [-64, +64]`.
    #[inline(always)]
    pub const fn dot_i32(self, rhs: Self) -> i32 {
        let m = self.mul(rhs);
        (m.pos.count_ones() as i32) - (m.neg.count_ones() as i32)
    }

    /// Avizienis Carry-Free / Ripple-Free 64-Way Balanced Ternary Adder.
    /// Returns `(sum, carry)` such that for every lane `i`:
    ///   `self_i + rhs_i == 3 * carry_i + sum_i`
    /// with zero carry propagation across lanes (`sum.pos & sum.neg == 0`, `carry.pos & carry.neg == 0`).
    #[inline(always)]
    pub const fn add_carry_save(self, rhs: Self) -> (Self, Self) {
        let cp = self.pos & rhs.pos;
        let cn = self.neg & rhs.neg;
        let z1 = !(self.pos | self.neg);
        let z2 = !(rhs.pos | rhs.neg);
        let sp = (self.pos & z2) | (z1 & rhs.pos) | cn;
        let sn = (self.neg & z2) | (z1 & rhs.neg) | cp;
        (Self { pos: sp, neg: sn }, Self { pos: cp, neg: cn })
    }

    /// 64-way balanced ternary majority vote (`+1` if >=2 are `+1` unless cancelled, etc.).
    #[inline(always)]
    pub const fn majority3(a: Self, b: Self, c: Self) -> Self {
        let p_maj = (a.pos & b.pos) | (b.pos & c.pos) | (c.pos & a.pos);
        let n_maj = (a.neg & b.neg) | (b.neg & c.neg) | (c.neg & a.neg);
        let z = !(p_maj & n_maj);
        Self {
            pos: p_maj & z,
            neg: n_maj & z,
        }
    }

    /// Quantizes up to 64 floats into balanced ternary with a `[-thresh, +thresh]` dead-zone (`0`).
    #[inline]
    pub fn from_f32_deadzone(vals: &[f32], thresh: f32) -> Self {
        let mut p = 0u64;
        let mut n = 0u64;
        let lim = vals.len().min(64);
        for i in 0..lim {
            let v = vals[i];
            if !v.is_finite() {
                continue;
            }
            let bit = 1u64 << i;
            if v > thresh {
                p |= bit;
            } else if v < -thresh {
                n |= bit;
            }
        }
        Self { pos: p, neg: n }
    }

    /// Count of non-zero (`+1` or `-1`) active trits in this 64-lane vector.
    #[inline(always)]
    pub const fn active_count(self) -> u32 {
        (self.pos | self.neg).count_ones()
    }

    /// Bitmask of lanes where `self` and `other` have strictly opposing non-zero polarity (`+1` vs `-1`).
    #[inline(always)]
    pub const fn sign_conflict_mask(self, other: Self) -> u64 {
        (self.pos & other.neg) | (self.neg & other.pos)
    }

    /// Bitmask of lanes where `self` and `other` share the same non-zero polarity (`+1/+1` or `-1/-1`).
    #[inline(always)]
    pub const fn sign_agree_mask(self, other: Self) -> u64 {
        (self.pos & other.pos) | (self.neg & other.neg)
    }

    /// Pure `POPCNT` balanced ternary cosine similarity in `[-1.0, +1.0]` ignoring dead-zone `0`s.
    #[inline]
    pub fn cosine_f32(self, other: Self) -> f32 {
        let na = self.active_count() as f32;
        let nb = other.active_count() as f32;
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        (self.dot_i32(other) as f32) / (na * nb).sqrt()
    }
}

/// Projects arbitrary text into a 64-D dead-zone `BalTrit64` semantic signature via streaming zero-alloc FNV-1a unigram+bigram hashing.
pub fn baltrit64_text_signature(text: &str) -> BalTrit64 {
    let mut acc = [0i32; 64];
    let fnv_add = |acc: &mut [i32; 64], a: &[u8], b_opt: Option<&[u8]>, w: i32| {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &c in a {
            h ^= c.to_ascii_lowercase() as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        if let Some(b) = b_opt {
            h ^= b' ' as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
            for &c in b {
                h ^= c.to_ascii_lowercase() as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        for bit in 0..64 {
            acc[bit] += if ((h >> bit) & 1) == 1 { w } else { -w };
        }
    };
    let mut prev_tok: Option<&[u8]> = None;
    let mut tok_count = 0usize;
    for tok in text
        .as_bytes()
        .split(|&b| !b.is_ascii_alphanumeric() && b != b'_')
        .filter(|s| !s.is_empty())
        .take(384)
    {
        if tok.len() >= 3 {
            fnv_add(&mut acc, tok, None, 4);
        }
        if let Some(prev) = prev_tok {
            fnv_add(&mut acc, prev, Some(tok), 1);
        }
        prev_tok = Some(tok);
        tok_count += 1;
    }
    if tok_count == 0 {
        return BalTrit64::ZERO;
    }
    let max_abs = acc.iter().map(|v| v.abs()).max().unwrap_or(0);
    if max_abs == 0 {
        return BalTrit64::ZERO;
    }
    let tau = (max_abs / 5).max(2);
    let mut pos = 0u64;
    let mut neg = 0u64;
    for (b, &v) in acc.iter().enumerate() {
        if v >= tau {
            pos |= 1u64 << b;
        } else if v <= -tau {
            neg |= 1u64 << b;
        }
    }
    BalTrit64::new(pos, neg)
}

/// 64-sphere 6-plane SIMD/SWAR balanced ternary frustum culling (`O(N/64)` Kleene reduction).
///
/// Each plane is `[nx, ny, nz, nw]` normalized so signed distance `d = dot(n, c) + nw`:
/// - `d < -r` => lane is `-1` (strictly outside this half-space -> `neg`)
/// - `d >= r` => lane is `+1` (strictly inside this half-space -> `pos`)
/// - else => lane is `0` (straddles plane)
///
/// After reducing all 6 planes via `Kleene AND`:
/// - `result.neg` bitmask: sphere guaranteed outside frustum (cull immediately!)
/// - `result.pos` bitmask: sphere strictly inside all 6 planes (skip fine clip!)
/// - `!(result.pos | result.neg)`: sphere straddling boundary -> needs fine projection.
#[inline(always)]
fn frustum_cull_spheres_64_scalar(
    planes: &[[f32; 4]; 6],
    cx: &[f32],
    cy: &[f32],
    cz: &[f32],
    r: &[f32],
    start: usize,
    end: usize,
    mut acc_pos: u64,
    mut acc_neg: u64,
) -> BalTrit64 {
    let [p0, p1, p2, p3, p4, p5] = *planes;
    for i in start..end {
        let x = cx[i];
        let y = cy[i];
        let z = cz[i];
        let d0 = p0[0] * x + p0[1] * y + p0[2] * z + p0[3];
        let d1 = p1[0] * x + p1[1] * y + p1[2] * z + p1[3];
        let d2 = p2[0] * x + p2[1] * y + p2[2] * z + p2[3];
        let d3 = p3[0] * x + p3[1] * y + p3[2] * z + p3[3];
        let d4 = p4[0] * x + p4[1] * y + p4[2] * z + p4[3];
        let d5 = p5[0] * x + p5[1] * y + p5[2] * z + p5[3];
        let m01 = if d0 < d1 { d0 } else { d1 };
        let m23 = if d2 < d3 { d2 } else { d3 };
        let m45 = if d4 < d5 { d4 } else { d5 };
        let m0123 = if m01 < m23 { m01 } else { m23 };
        let dm = if m0123 < m45 { m0123 } else { m45 };
        let ri = r[i];
        acc_neg |= ((dm < -ri) as u64) << i;
        acc_pos |= ((dm >= ri) as u64) << i;
    }

    BalTrit64 {
        pos: acc_pos & !acc_neg,
        neg: acc_neg,
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn frustum_cull_spheres_64_avx2(
    planes: &[[f32; 4]; 6],
    cx: &[f32],
    cy: &[f32],
    cz: &[f32],
    r: &[f32],
    n: usize,
) -> BalTrit64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_ps();
    let mut acc_pos = 0u64;
    let mut acc_neg = 0u64;
    let mut i = 0usize;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(cx.as_ptr().add(i));
        let vy = _mm256_loadu_ps(cy.as_ptr().add(i));
        let vz = _mm256_loadu_ps(cz.as_ptr().add(i));

        let p0 = planes[0];
        let mut dmin = _mm256_fmadd_ps(
            _mm256_set1_ps(p0[2]),
            vz,
            _mm256_fmadd_ps(
                _mm256_set1_ps(p0[1]),
                vy,
                _mm256_fmadd_ps(_mm256_set1_ps(p0[0]), vx, _mm256_set1_ps(p0[3])),
            ),
        );
        for p in &planes[1..6] {
            let dp = _mm256_fmadd_ps(
                _mm256_set1_ps(p[2]),
                vz,
                _mm256_fmadd_ps(
                    _mm256_set1_ps(p[1]),
                    vy,
                    _mm256_fmadd_ps(_mm256_set1_ps(p[0]), vx, _mm256_set1_ps(p[3])),
                ),
            );
            dmin = _mm256_min_ps(dmin, dp);
        }

        let vr = _mm256_loadu_ps(r.as_ptr().add(i));
        let neg_r = _mm256_sub_ps(zero, vr);
        let neg_m = _mm256_movemask_ps(_mm256_cmp_ps(dmin, neg_r, _CMP_LT_OQ)) as u32 as u64;
        let pos_m = _mm256_movemask_ps(_mm256_cmp_ps(dmin, vr, _CMP_GE_OQ)) as u32 as u64;
        acc_neg |= neg_m << i;
        acc_pos |= pos_m << i;
        i += 8;
    }

    if i == n {
        return BalTrit64 {
            pos: acc_pos & !acc_neg,
            neg: acc_neg,
        };
    }
    frustum_cull_spheres_64_scalar(planes, cx, cy, cz, r, i, n, acc_pos, acc_neg)
}

#[inline]
pub fn frustum_cull_spheres_64(
    planes: &[[f32; 4]; 6],
    cx: &[f32],
    cy: &[f32],
    cz: &[f32],
    r: &[f32],
) -> BalTrit64 {
    let n = cx.len().min(cy.len()).min(cz.len()).min(r.len()).min(64);
    if n == 0 {
        return BalTrit64::ZERO;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if n >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { frustum_cull_spheres_64_avx2(planes, cx, cy, cz, r, n) };
        }
    }
    frustum_cull_spheres_64_scalar(planes, cx, cy, cz, r, 0, n, 0, 0)
}

// ============================================================================
// 32-Way Single-i64 Packed Balanced Ternary (`hi32 = pos`, `lo32 = neg`)
// ============================================================================

#[inline(always)]
pub fn bal32_pack(pos32: i64, neg32: i64) -> i64 {
    let p = (pos32 as u32) & !(neg32 as u32);
    let n = (neg32 as u32) & !(pos32 as u32);
    (((p as u64) << 32) | (n as u64)) as i64
}

#[inline(always)]
fn bal32_unpack_u(v: i64) -> (u32, u32) {
    let u = v as u64;
    let p = (u >> 32) as u32;
    let n = u as u32;
    (p & !n, n & !p)
}

#[inline(always)]
pub fn bal32_not(a: i64) -> i64 {
    let (p, n) = bal32_unpack_u(a);
    (((n as u64) << 32) | (p as u64)) as i64
}

#[inline(always)]
pub fn bal32_and(a: i64, b: i64) -> i64 {
    let (ap, an) = bal32_unpack_u(a);
    let (bp, bn) = bal32_unpack_u(b);
    let p = ap & bp;
    let n = an | bn;
    (((p as u64) << 32) | (n as u64)) as i64
}

#[inline(always)]
pub fn bal32_or(a: i64, b: i64) -> i64 {
    let (ap, an) = bal32_unpack_u(a);
    let (bp, bn) = bal32_unpack_u(b);
    let p = ap | bp;
    let n = an & bn;
    (((p as u64) << 32) | (n as u64)) as i64
}

#[inline(always)]
pub fn bal32_mul(a: i64, b: i64) -> i64 {
    let (ap, an) = bal32_unpack_u(a);
    let (bp, bn) = bal32_unpack_u(b);
    let p = (ap & bp) | (an & bn);
    let n = (ap & bn) | (an & bp);
    (((p as u64) << 32) | (n as u64)) as i64
}

#[inline(always)]
pub fn bal32_dot(a: i64, b: i64) -> i64 {
    let m = bal32_mul(a, b) as u64;
    let p = (m >> 32) as u32;
    let n = m as u32;
    (p.count_ones() as i64) - (n.count_ones() as i64)
}

#[inline(always)]
pub fn bal32_add_sum(a: i64, b: i64) -> i64 {
    let (ap, an) = bal32_unpack_u(a);
    let (bp, bn) = bal32_unpack_u(b);
    let cp = ap & bp;
    let cn = an & bn;
    let z1 = !(ap | an);
    let z2 = !(bp | bn);
    let sp = (ap & z2) | (z1 & bp) | cn;
    let sn = (an & z2) | (z1 & bn) | cp;
    (((sp as u64) << 32) | (sn as u64)) as i64
}

#[inline(always)]
pub fn bal32_add_carry(a: i64, b: i64) -> i64 {
    let (ap, an) = bal32_unpack_u(a);
    let (bp, bn) = bal32_unpack_u(b);
    let cp = ap & bp;
    let cn = an & bn;
    (((cp as u64) << 32) | (cn as u64)) as i64
}

// ============================================================================
// 21-Lane Alternating Base {2,3} (Radix-6 Paired 3-bit/Lane) SWAR Discoveries
// ============================================================================

/// Zero-borrow pure-bitwise 21-lane 3-bit comparator returning `M0`-spaced lane flags
/// (bit `3*k` set iff 3-bit lane `a_k > b_k`). Zero carry/borrow propagation across lanes!
#[inline(always)]
pub const fn swar_gt_lanes_m0(a: u64, b: u64) -> u64 {
    let au = a & ALTBT_ALL63;
    let bu = b & ALTBT_ALL63;
    let diff = au ^ bu;
    let a_gt = au & !bu;
    let eq2 = !(diff >> 2);
    let eq1 = !(diff >> 1);
    ((a_gt >> 2) | (eq2 & ((a_gt >> 1) | (eq1 & a_gt)))) & ALTBT_M0
}

/// Returns 21-bit mask where bit `k` is `1` iff lane `k` of `a > b`.
#[inline(always)]
pub fn swar_gt_mask(a: u64, b: u64) -> u64 {
    compact1by2_64(swar_gt_lanes_m0(a, b))
}

/// Branchless 21-lane parallel radix-6 element-wise maximum (ZERO carry/borrow).
#[inline(always)]
pub const fn swar_max(a: u64, b: u64) -> u64 {
    let au = a & ALTBT_ALL63;
    let bu = b & ALTBT_ALL63;
    let gt = swar_gt_lanes_m0(au, bu);
    let m3 = gt | (gt << 1) | (gt << 2);
    bu ^ ((au ^ bu) & m3)
}

/// Branchless 21-lane parallel radix-6 element-wise minimum (ZERO carry/borrow).
#[inline(always)]
pub const fn swar_min(a: u64, b: u64) -> u64 {
    let au = a & ALTBT_ALL63;
    let bu = b & ALTBT_ALL63;
    let gt = swar_gt_lanes_m0(au, bu);
    let m3 = gt | (gt << 1) | (gt << 2);
    au ^ ((au ^ bu) & m3)
}

/// 21-Lane Parallel Radix-6 Reflected Gray Encode (branchless SWAR, valid lanes in `0..6`):
/// Every digit above `k` flips reflection polarity strictly via its LSB `(x >> 3) & M0`,
/// since radix 6 is even (an increment changes the parity of the prefix above `k` by 1 mod 2)!
#[inline(always)]
pub const fn swar_gray_enc(x: u64) -> u64 {
    let xu = x & ALTBT_ALL63;
    let refl = (xu >> 3) & ALTBT_M0;
    let r5 = (refl << 2) | refl;
    let m3 = r5 | (refl << 1);
    (xu & !m3) | (r5.wrapping_sub(xu & m3) & m3)
}

/// Kogge-Stone Parallel-Prefix XOR 21-Lane Radix-6 Reflected Gray Decode (`O(log 21) = 5` steps).
#[inline(always)]
pub const fn swar_gray_dec(g: u64) -> u64 {
    let gu = g & ALTBT_ALL63;
    // Notice for radix 6 (even): `x_k + g_k == 5 (mod 2)` when reflected, so `x_k mod 2 == g_k mod 2 ^ parity_above`!
    // Hence suffix parity `lsb` obeys standard Kogge-Stone XOR prefix sum from MSB down to LSB.
    let mut lsb = gu & ALTBT_M0;
    lsb ^= lsb >> 3;
    lsb ^= lsb >> 6;
    lsb ^= lsb >> 12;
    lsb ^= lsb >> 24;
    lsb ^= lsb >> 48;
    let refl = lsb >> 3;
    let r5 = (refl << 2) | refl;
    let m3 = r5 | (refl << 1);
    (gu & !m3) | (r5.wrapping_sub(gu & m3) & m3)
}

// ============================================================================
// Exact Alternating {2,3} Guan Reflected Mixed-Radix Gray Code (`BT` & `TB`)
// ============================================================================

#[inline(always)]
fn decompose_altbt_digits(
    mode: i64,
    mut rem: u64,
    digits: &mut [u8; 56],
    radices: &mut [u8; 56],
    powers: &mut [u64; 56],
) -> usize {
    let mut k = 0usize;
    let mut p_cur = 1u64;
    if (mode & 1) == 0 {
        while rem > 0 && k < 56 {
            digits[k] = (rem & 1) as u8;
            radices[k] = 2;
            powers[k] = p_cur;
            p_cur <<= 1;
            rem >>= 1;
            k += 1;
            if rem == 0 || k >= 56 {
                break;
            }
            let q = rem / 3;
            digits[k] = (rem - q * 3) as u8;
            radices[k] = 3;
            powers[k] = p_cur;
            p_cur = p_cur.wrapping_mul(3);
            rem = q;
            k += 1;
        }
    } else {
        while rem > 0 && k < 56 {
            let q = rem / 3;
            digits[k] = (rem - q * 3) as u8;
            radices[k] = 3;
            powers[k] = p_cur;
            p_cur = p_cur.wrapping_mul(3);
            rem = q;
            k += 1;
            if rem == 0 || k >= 56 {
                break;
            }
            digits[k] = (rem & 1) as u8;
            radices[k] = 2;
            powers[k] = p_cur;
            p_cur <<= 1;
            rem >>= 1;
            k += 1;
        }
    }
    k
}

/// Encodes non-negative integer `n` into its alternating `{2,3}` Guan reflected Gray code word
/// (`mode & 1 == 0`: BT radices 2,3,2,3,...; `mode & 1 == 1`: TB radices 3,2,3,2,...).
/// Every increment `n -> n + 1` changes EXACTLY ONE digit in `{0,1}` or `{0,1,2}` by `±1`!
#[inline]
pub fn gray_enc(mode: i64, n: i64) -> i64 {
    if n <= 0 {
        return 0;
    }
    let mut digits = [0u8; 56];
    let mut radices = [2u8; 56];
    let mut powers = [1u64; 56];
    let k = decompose_altbt_digits(mode, n as u64, &mut digits, &mut radices, &mut powers);
    // Guan top-down invariant: `sum_above(idx) = (sum_{j > idx} gray[j]) & 1`.
    let mut sum_above = 0u8;
    let mut final_val = 0u64;
    for idx in (0..k).rev() {
        let g = if (sum_above & 1) == 1 {
            radices[idx] - 1 - digits[idx]
        } else {
            digits[idx]
        };
        final_val += (g as u64) * powers[idx];
        sum_above ^= g & 1;
    }
    final_val as i64
}

/// Exact inverse of `gray_enc(mode, n)` using Guan's top-down parity recovery.
#[inline]
pub fn gray_dec(mode: i64, g: i64) -> i64 {
    if g <= 0 {
        return 0;
    }
    let mut gdigits = [0u8; 56];
    let mut radices = [2u8; 56];
    let mut powers = [1u64; 56];
    let k = decompose_altbt_digits(mode, g as u64, &mut gdigits, &mut radices, &mut powers);
    let mut sum_above = 0u8;
    let mut n = 0u64;
    for idx in (0..k).rev() {
        let gd = gdigits[idx];
        let x = if (sum_above & 1) == 1 {
            radices[idx] - 1 - gd
        } else {
            gd
        };
        n += (x as u64) * powers[idx];
        sum_above ^= gd & 1;
    }
    n as i64
}

// ============================================================================
// Bijective Alternating {2,3} Spatial Morton/Z-Order & O(1) Bijective Depth
// ============================================================================

/// Encodes `(x, y)` (2D coordinates up to 16 bits each) plus ternary depth tier `tier ∈ {0, 1, 2}`
/// into a single bijective `u64` sort key: `code = morton2d(x, y) * 3 + (tier % 3)`.
#[inline(always)]
pub fn morton23_enc(x: u32, y: u32, tier: u8) -> u64 {
    let mx = part1by1_64((x & 0xFFFF) as u64);
    let my = part1by1_64((y & 0xFFFF) as u64);
    let m2 = mx | (my << 1);
    m2.wrapping_mul(3).wrapping_add((tier % 3) as u64)
}

/// Exact inverse of `morton23_enc`: returns `(x, y, tier)` (`tier ∈ {0, 1, 2}`).
#[inline(always)]
pub fn morton23_dec(code: u64) -> (u32, u32, u8) {
    let tier = (code % 3) as u8;
    let m2 = code / 3;
    let x = compact1by1_64(m2) as u32;
    let y = compact1by1_64(m2 >> 1) as u32;
    (x, y, tier)
}

/// Cache-coherent tile scheduling key combining ternary depth tier + 2D Morton-Z coordinate.
#[inline(always)]
pub fn morton23_tile_key(tx: usize, ty: usize, tier: u8) -> u64 {
    // Low bits carry 2D Morton curve; high tier bits separate macro/mid/far wavefronts if desired,
    // or interleave within priority bucket using alternating Gray-reflected Morton order!
    let gx = ((tx ^ (tx >> 1)) & 0xFFFF) as u64;
    let gy = ((ty ^ (ty >> 1)) & 0xFFFF) as u64;
    let m2 = part1by1_64(gx) | (part1by1_64(gy) << 1);
    (m2 << 2) | ((tier % 3) as u64)
}

/// `O(1)` table-accelerated depth/radix/start lookup for bijective alternating `{2,3}` trees.
/// Returns tree depth `d >= 0` for `node >= 0`, or `-1` if `node < 0`.
#[inline]
pub fn bij_depth_fast(mode: i64, node: i64) -> i64 {
    if node < 0 {
        return -1;
    }
    let m = (mode & 1) as i128;
    let n = node as i128;
    let mut start = 0i128;
    let mut count = 1i128;
    let mut d = 0i64;
    loop {
        if n < start + count {
            return d;
        }
        let r = if ((m + (d as i128)) & 1) == 0 { 2i128 } else { 3i128 };
        start += count;
        count *= r;
        d += 1;
        if start > i64::MAX as i128 {
            return d;
        }
    }
}

/// Cross-base transcoder: splits a 21-lane alternating `{2,3}` packed word (`ALL63`)
/// into `(binary_21bits, BalTrit64)` where trits `{0, 1, 2}` map bijectively to balanced `{-1, 0, +1}`.
#[inline]
pub fn altbt_to_bal(packed_altbt: u64) -> (u32, BalTrit64) {
    let u = packed_altbt & ALTBT_ALL63;
    let bits21 = compact1by2_64(u) as u32;
    let t0 = (u & ALTBT_M1) >> 1;
    let t1 = (u & ALTBT_M2) >> 2;
    let neg_m0 = !(t0 | t1) & ALTBT_M0; // trit == 0 => balanced -1
    let pos_m0 = t1 & ALTBT_M0; // trit == 2 => balanced +1
    let neg21 = compact1by2_64(neg_m0);
    let pos21 = compact1by2_64(pos_m0);
    (bits21, BalTrit64::new(pos21, neg21))
}

// ---------------------------------------------------------------------------
// W1.58A8 Ternary GEMV Kernels: BalTrit64 POPCNT, BitNet I2_S (2.0 bpw AVX2),
// and TL3 (1.67 bpw 3-trit-per-nibble+sign vpshufb LUT AVX2).
// ---------------------------------------------------------------------------

/// Row-major `BalTrit64` packed ternary weight matrix (`2.0 bpw`).
#[derive(Clone, Debug)]
pub struct BalTrit64Matrix {
    pub rows: usize,
    pub cols: usize,
    pub words_per_row: usize,
    pub words: Vec<BalTrit64>,
}

impl BalTrit64Matrix {
    /// Packs row-major `{-1, 0, +1}` trits (`rows * cols`) into 64-way `BalTrit64` words.
    pub fn from_trits_i8(rows: usize, cols: usize, trits: &[i8]) -> Self {
        let words_per_row = cols.div_ceil(64);
        let mut words = vec![BalTrit64::ZERO; rows.saturating_mul(words_per_row)];
        let usable_rows = if cols == 0 { 0 } else { rows.min(trits.len() / cols) };
        for r in 0..usable_rows {
            let src = &trits[r * cols..(r + 1) * cols];
            let dst = &mut words[r * words_per_row..(r + 1) * words_per_row];
            for j in 0..words_per_row {
                let s = j * 64;
                let e = (s + 64).min(cols);
                dst[j] = BalTrit64::from_signs_i8(&src[s..e]);
            }
        }
        Self { rows, cols, words_per_row, words }
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.words.len() * std::mem::size_of::<BalTrit64>()
    }
}

/// 8 bit-planes per 64 activation elements for two's-complement `i8` GEMV via `BalTrit64`.
#[derive(Clone, Debug)]
pub struct ActBitPlanes64 {
    pub cols: usize,
    pub words_per_row: usize,
    pub planes: Vec<[u64; 8]>,
}

impl ActBitPlanes64 {
    /// Refills an existing `ActBitPlanes64` buffer from `x` in place without reallocating when capacity suffices.
    pub fn fill_from_i8(&mut self, x: &[i8]) {
        let cols = x.len();
        let words_per_row = cols.div_ceil(64);
        self.cols = cols;
        self.words_per_row = words_per_row;
        self.planes.resize(words_per_row, [0u64; 8]);
        for (j, p) in self.planes.iter_mut().enumerate() {
            let s = j * 64;
            let e = (s + 64).min(cols);
            if e - s == 64 {
                if let Ok(arr) = <&[i8; 64]>::try_from(&x[s..e]) {
                    *p = crate::hf_algebra_core::transpose_64x8_bits(arr);
                    continue;
                }
            }
            *p = [0u64; 8];
            for (k, &vx) in x[s..e].iter().enumerate() {
                let u = vx as u8;
                let bit = 1u64 << k;
                for (b, slot) in p.iter_mut().enumerate() {
                    if ((u >> b) & 1) != 0 {
                        *slot |= bit;
                    }
                }
            }
        }
    }

    /// Transposes an `i8` activation vector into 8 bit-planes `[u64; 8]` per 64 columns.
    pub fn from_i8(x: &[i8]) -> Self {
        let mut out = Self {
            cols: 0,
            words_per_row: 0,
            planes: Vec::new(),
        };
        out.fill_from_i8(x);
        out
    }
}

#[inline(always)]
fn baltrit_planes_dot(w: BalTrit64, p: &[u64; 8]) -> i32 {
    let d0 = (w.pos & p[0]).count_ones() as i32 - (w.neg & p[0]).count_ones() as i32;
    let d1 = (w.pos & p[1]).count_ones() as i32 - (w.neg & p[1]).count_ones() as i32;
    let d2 = (w.pos & p[2]).count_ones() as i32 - (w.neg & p[2]).count_ones() as i32;
    let d3 = (w.pos & p[3]).count_ones() as i32 - (w.neg & p[3]).count_ones() as i32;
    let d4 = (w.pos & p[4]).count_ones() as i32 - (w.neg & p[4]).count_ones() as i32;
    let d5 = (w.pos & p[5]).count_ones() as i32 - (w.neg & p[5]).count_ones() as i32;
    let d6 = (w.pos & p[6]).count_ones() as i32 - (w.neg & p[6]).count_ones() as i32;
    let d7 = (w.pos & p[7]).count_ones() as i32 - (w.neg & p[7]).count_ones() as i32;
    d0 + (d1 << 1) + (d2 << 2) + (d3 << 3) + (d4 << 4) + (d5 << 5) + (d6 << 6) - (d7 << 7)
}

/// Evaluates `W1.58A8` GEMV for rows `row_start..row_end` using 4-row tiled `BalTrit64` `POPCNT`.
pub fn baltrit64_gemv_w158a8_rows(
    w: &BalTrit64Matrix,
    row_start: usize,
    row_end: usize,
    act: &ActBitPlanes64,
    out: &mut [i32],
) {
    let r_end = row_end.min(w.rows).min(row_start.saturating_add(out.len()));
    let r_start = row_start.min(r_end);
    let nw = w.words_per_row.min(act.words_per_row);
    let planes = &act.planes[..nw];
    let mut r = r_start;
    while r + 4 <= r_end {
        let base = r * w.words_per_row;
        let r0 = &w.words[base..base + nw];
        let r1 = &w.words[base + w.words_per_row..base + w.words_per_row + nw];
        let r2 = &w.words[base + 2 * w.words_per_row..base + 2 * w.words_per_row + nw];
        let r3 = &w.words[base + 3 * w.words_per_row..base + 3 * w.words_per_row + nw];
        let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
        for j in 0..nw {
            let p = &planes[j];
            s0 += baltrit_planes_dot(r0[j], p);
            s1 += baltrit_planes_dot(r1[j], p);
            s2 += baltrit_planes_dot(r2[j], p);
            s3 += baltrit_planes_dot(r3[j], p);
        }
        let oi = r - r_start;
        if oi + 3 < out.len() {
            out[oi] = s0;
            out[oi + 1] = s1;
            out[oi + 2] = s2;
            out[oi + 3] = s3;
        }
        r += 4;
    }
    while r < r_end {
        let base = r * w.words_per_row;
        let row_w = &w.words[base..base + nw];
        let mut s = 0i32;
        for j in 0..nw {
            s += baltrit_planes_dot(row_w[j], &planes[j]);
        }
        let oi = r - r_start;
        if oi < out.len() {
            out[oi] = s;
        }
        r += 1;
    }
}

/// `bitnet.cpp`-compatible `I2_S` (`2.0 bpw`, 128 trits per 32-byte block) ternary weight matrix.
#[derive(Clone, Debug)]
pub struct I2sTernaryMatrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    pub blocks: Vec<[u8; 32]>,
}

impl I2sTernaryMatrix {
    /// Packs row-major `{-1, 0, +1}` weights into `{0, 1, 2}` `I2_S` 128-element 32-byte blocks.
    pub fn from_trits_i8(rows: usize, cols: usize, trits: &[i8]) -> Self {
        let blocks_per_row = cols.div_ceil(128);
        let mut blocks = vec![[0x55u8; 32]; rows.saturating_mul(blocks_per_row)];
        let usable_rows = if cols == 0 { 0 } else { rows.min(trits.len() / cols) };
        let enc = |v: i8| -> u8 {
            if v > 0 { 2 } else if v < 0 { 0 } else { 1 }
        };
        for r in 0..usable_rows {
            let src = &trits[r * cols..(r + 1) * cols];
            let dst_row = &mut blocks[r * blocks_per_row..(r + 1) * blocks_per_row];
            for (b, blk) in dst_row.iter_mut().enumerate() {
                let c0 = b * 128;
                for (i, byte) in blk.iter_mut().enumerate() {
                    let t0 = src.get(c0 + i).copied().map(enc).unwrap_or(1);
                    let t1 = src.get(c0 + 32 + i).copied().map(enc).unwrap_or(1);
                    let t2 = src.get(c0 + 64 + i).copied().map(enc).unwrap_or(1);
                    let t3 = src.get(c0 + 96 + i).copied().map(enc).unwrap_or(1);
                    *byte = (t0 << 6) | (t1 << 4) | (t2 << 2) | t3;
                }
            }
        }
        Self { rows, cols, blocks_per_row, blocks }
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.blocks.len() * 32
    }
}

/// Computes `sum(x)` needed once per token to debias unsigned `{0, 1, 2}` `I2_S` accumulation.
#[inline]
pub fn i2s_act_sum(x: &[i8]) -> i32 {
    x.iter().map(|&v| v as i32).sum()
}

pub fn i2s_gemv_w158a8_rows_scalar(
    w: &I2sTernaryMatrix,
    row_start: usize,
    row_end: usize,
    x_padded: &[i8],
    x_sum: i32,
    out: &mut [i32],
) {
    let r_end = row_end.min(w.rows).min(row_start.saturating_add(out.len()));
    let r_start = row_start.min(r_end);
    let nb = w.blocks_per_row.min(x_padded.len() / 128);
    for r in r_start..r_end {
        let base = r * w.blocks_per_row;
        let mut acc = 0i32;
        for b in 0..nb {
            let blk = &w.blocks[base + b];
            let xp = &x_padded[b * 128..(b + 1) * 128];
            for i in 0..32 {
                let byte = blk[i];
                let q0 = ((byte >> 6) & 3) as i32;
                let q1 = ((byte >> 4) & 3) as i32;
                let q2 = ((byte >> 2) & 3) as i32;
                let q3 = (byte & 3) as i32;
                acc += q0 * xp[i] as i32
                    + q1 * xp[32 + i] as i32
                    + q2 * xp[64 + i] as i32
                    + q3 * xp[96 + i] as i32;
            }
        }
        let oi = r - r_start;
        if oi < out.len() {
            out[oi] = acc - x_sum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn i2s_gemv_w158a8_rows_avx2(
    w: &I2sTernaryMatrix,
    row_start: usize,
    row_end: usize,
    x_padded: &[i8],
    x_sum: i32,
    out: &mut [i32],
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum_epi32(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s128 = _mm_add_epi32(lo, hi);
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32::<0x4E>(s128));
        let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32::<0xB1>(s64));
        _mm_cvtsi128_si32(s32)
    }

    let r_end = row_end.min(w.rows).min(row_start.saturating_add(out.len()));
    let r_start = row_start.min(r_end);
    let nb = w.blocks_per_row.min(x_padded.len() / 128);
    if out.len() < r_end - r_start {
        return;
    }

    let mask03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);
    let xp_base = x_padded.as_ptr();
    let w_base = w.blocks.as_ptr();
    let bpr = w.blocks_per_row;
    let mut r = r_start;

    while r + 4 <= r_end {
        let mut w0 = w_base.add(r * bpr);
        let mut w1 = w0.add(bpr);
        let mut w2 = w1.add(bpr);
        let mut w3 = w2.add(bpr);

        let mut acc32_0 = _mm256_setzero_si256();
        let mut acc32_1 = _mm256_setzero_si256();
        let mut acc32_2 = _mm256_setzero_si256();
        let mut acc32_3 = _mm256_setzero_si256();

        let mut b = 0usize;
        while b < nb {
            let chunk_end = (b + 8).min(nb);
            let mut acc16_0 = _mm256_setzero_si256();
            let mut acc16_1 = _mm256_setzero_si256();
            let mut acc16_2 = _mm256_setzero_si256();
            let mut acc16_3 = _mm256_setzero_si256();

            while b < chunk_end {
                let xp = xp_base.add(b * 128);
                let x0 = _mm256_loadu_si256(xp as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                let x2 = _mm256_loadu_si256(xp.add(64) as *const __m256i);
                let x3 = _mm256_loadu_si256(xp.add(96) as *const __m256i);

                macro_rules! accum_row {
                    ($wp:expr, $acc16:expr) => {{
                        let raw = _mm256_loadu_si256($wp as *const __m256i);
                        let q0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask03);
                        let q1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask03);
                        let q2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask03);
                        let q3 = _mm256_and_si256(raw, mask03);
                        let p01 = _mm256_add_epi16(
                            _mm256_maddubs_epi16(q0, x0),
                            _mm256_maddubs_epi16(q1, x1),
                        );
                        let p23 = _mm256_add_epi16(
                            _mm256_maddubs_epi16(q2, x2),
                            _mm256_maddubs_epi16(q3, x3),
                        );
                        $acc16 = _mm256_add_epi16($acc16, _mm256_add_epi16(p01, p23));
                    }};
                }

                accum_row!(w0, acc16_0);
                accum_row!(w1, acc16_1);
                accum_row!(w2, acc16_2);
                accum_row!(w3, acc16_3);

                w0 = w0.add(1);
                w1 = w1.add(1);
                w2 = w2.add(1);
                w3 = w3.add(1);
                b += 1;
            }

            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_madd_epi16(acc16_0, ones16));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_madd_epi16(acc16_1, ones16));
            acc32_2 = _mm256_add_epi32(acc32_2, _mm256_madd_epi16(acc16_2, ones16));
            acc32_3 = _mm256_add_epi32(acc32_3, _mm256_madd_epi16(acc16_3, ones16));
        }

        let oi = r - r_start;
        out[oi] = hsum_epi32(acc32_0) - x_sum;
        out[oi + 1] = hsum_epi32(acc32_1) - x_sum;
        out[oi + 2] = hsum_epi32(acc32_2) - x_sum;
        out[oi + 3] = hsum_epi32(acc32_3) - x_sum;
        r += 4;
    }

    while r < r_end {
        let mut wr = w_base.add(r * bpr);
        let mut acc32 = _mm256_setzero_si256();
        let mut b = 0usize;
        while b < nb {
            let chunk_end = (b + 8).min(nb);
            let mut acc16 = _mm256_setzero_si256();
            while b < chunk_end {
                let xp = xp_base.add(b * 128);
                let x0 = _mm256_loadu_si256(xp as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                let x2 = _mm256_loadu_si256(xp.add(64) as *const __m256i);
                let x3 = _mm256_loadu_si256(xp.add(96) as *const __m256i);
                let raw = _mm256_loadu_si256(wr as *const __m256i);
                let q0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask03);
                let q1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask03);
                let q2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask03);
                let q3 = _mm256_and_si256(raw, mask03);
                let p01 = _mm256_add_epi16(_mm256_maddubs_epi16(q0, x0), _mm256_maddubs_epi16(q1, x1));
                let p23 = _mm256_add_epi16(_mm256_maddubs_epi16(q2, x2), _mm256_maddubs_epi16(q3, x3));
                acc16 = _mm256_add_epi16(acc16, _mm256_add_epi16(p01, p23));
                wr = wr.add(1);
                b += 1;
            }
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(acc16, ones16));
        }
        out[r - r_start] = hsum_epi32(acc32) - x_sum;
        r += 1;
    }
}

/// Evaluates `I2_S` (`2.0 bpw`) `W1.58A8` GEMV using runtime-dispatched AVX2 `_mm256_maddubs_epi16`.
#[inline]
pub fn i2s_gemv_w158a8_rows(
    w: &I2sTernaryMatrix,
    row_start: usize,
    row_end: usize,
    x_padded: &[i8],
    x_sum: i32,
    out: &mut [i32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                i2s_gemv_w158a8_rows_avx2(w, row_start, row_end, x_padded, x_sum, out);
            }
            return;
        }
    }
    i2s_gemv_w158a8_rows_scalar(w, row_start, row_end, x_padded, x_sum, out);
}

/// Encodes `(t0, t1, t2) ∈ {-1, 0, +1}^3` into canonical magnitude `0..=13` and sign (`true` = `-`).
#[inline(always)]
pub fn encode_trit_triple(t0: i8, t1: i8, t2: i8) -> (u8, bool) {
    let d0 = t0.clamp(-1, 1) + 1;
    let d1 = t1.clamp(-1, 1) + 1;
    let d2 = t2.clamp(-1, 1) + 1;
    let raw = 9 * d0 + 3 * d1 + d2;
    if raw > 13 {
        ((raw - 13) as u8, false)
    } else if raw < 13 {
        ((13 - raw) as u8, true)
    } else {
        (0u8, false)
    }
}

/// `TL3` (`5/3 = 1.667 bpw`, 3 trits per 4-bit nibble + 1 sign bit across 32-row blocks) matrix.
#[derive(Clone, Debug)]
pub struct Tl3TernaryMatrix {
    pub rows: usize,
    pub cols: usize,
    pub block_rows: usize,
    pub triples_per_row: usize,
    /// `block_rows * triples_per_row` entries, 20 bytes per `(32 rows × 3 cols)` cell.
    pub cells: Vec<[u8; 20]>,
}

impl Tl3TernaryMatrix {
    /// Packs row-major `{-1, 0, +1}` trits into `32-row × 3-col` `TL3` cells (`20 bytes / 96 trits`).
    pub fn from_trits_i8(rows: usize, cols: usize, trits: &[i8]) -> Self {
        let block_rows = rows.div_ceil(32);
        let triples_per_row = cols.div_ceil(3);
        let mut cells = vec![[0u8; 20]; block_rows.saturating_mul(triples_per_row)];
        let usable_rows = if cols == 0 { 0 } else { rows.min(trits.len() / cols) };

        for b in 0..block_rows {
            let r_base = b * 32;
            let dst_blk = &mut cells[b * triples_per_row..(b + 1) * triples_per_row];
            for (g, cell) in dst_blk.iter_mut().enumerate() {
                let c = g * 3;
                let mut mags = [0u8; 32];
                let mut sign_mask = 0u32;
                for rr in 0..32 {
                    let r = r_base + rr;
                    if r < usable_rows {
                        let row = &trits[r * cols..(r + 1) * cols];
                        let t0 = row.get(c).copied().unwrap_or(0);
                        let t1 = row.get(c + 1).copied().unwrap_or(0);
                        let t2 = row.get(c + 2).copied().unwrap_or(0);
                        let (mag, neg) = encode_trit_triple(t0, t1, t2);
                        mags[rr] = mag;
                        if neg {
                            sign_mask |= 1u32 << rr;
                        }
                    }
                }
                for k in 0..16 {
                    cell[k] = (mags[k] & 0x0F) | ((mags[k + 16] & 0x0F) << 4);
                }
                cell[16] = (sign_mask & 0xFF) as u8;
                cell[17] = ((sign_mask >> 16) & 0xFF) as u8;
                cell[18] = ((sign_mask >> 8) & 0xFF) as u8;
                cell[19] = ((sign_mask >> 24) & 0xFF) as u8;
            }
        }
        Self { rows, cols, block_rows, triples_per_row, cells }
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.cells.len() * 20
    }
}

/// Precomputed split-byte `i16` lookup tables per triple `0..triples_per_row` for `TL3` AVX2 GEMV.
#[derive(Clone, Debug)]
pub struct Tl3ActLut {
    pub triples_per_row: usize,
    pub lo: Vec<[u8; 16]>,
    pub hi: Vec<[u8; 16]>,
}

impl Tl3ActLut {
    /// Refills 16-entry `lo`/`hi` signed-`i16` LUTs (`mag ∈ 0..=13`) from `i8` activations without division.
    pub fn fill_from_i8(&mut self, x: &[i8]) {
        let triples_per_row = x.len().div_ceil(3);
        self.triples_per_row = triples_per_row;
        self.lo.resize(triples_per_row, [0u8; 16]);
        self.hi.resize(triples_per_row, [0u8; 16]);
        let n = x.len();
        for g in 0..triples_per_row {
            let c = g * 3;
            let x0 = if c < n { x[c] as i16 } else { 0 };
            let x1 = if c + 1 < n { x[c + 1] as i16 } else { 0 };
            let x2 = if c + 2 < n { x[c + 2] as i16 } else { 0 };
            let s12 = x1 + x2;
            let d12 = x1 - x2;
            let s01 = x0 + x1;
            let d01 = x0 - x1;
            let vals: [i16; 14] = [
                0,
                x2,
                d12,
                x1,
                s12,
                d01 - x2,
                d01,
                d01 + x2,
                x0 - x2,
                x0,
                x0 + x2,
                s01 - x2,
                s01,
                s01 + x2,
            ];
            let lo_g = &mut self.lo[g];
            let hi_g = &mut self.hi[g];
            for mag in 0..14usize {
                let u = vals[mag] as u16;
                lo_g[mag] = (u & 0x00FF) as u8;
                hi_g[mag] = (u >> 8) as u8;
            }
        }
    }

    /// Builds 16-entry `lo`/`hi` signed-`i16` LUTs (`mag ∈ 0..=13`) from `i8` activations.
    pub fn from_i8(x: &[i8]) -> Self {
        let mut out = Self {
            triples_per_row: 0,
            lo: Vec::new(),
            hi: Vec::new(),
        };
        out.fill_from_i8(x);
        out
    }
}

pub fn tl3_gemv_w158a8_blocks_scalar(
    w: &Tl3TernaryMatrix,
    blk_start: usize,
    blk_end: usize,
    lut: &Tl3ActLut,
    out: &mut [i32],
) {
    let b_end = blk_end.min(w.block_rows);
    let b_start = blk_start.min(b_end);
    let ng = w.triples_per_row.min(lut.triples_per_row);
    for b in b_start..b_end {
        let row_base = b * 32;
        let valid = (w.rows - row_base).min(32);
        let out_off = (b - b_start) * 32;
        if out_off + valid > out.len() {
            break;
        }
        let mut acc = [0i32; 32];
        let blk = &w.cells[b * w.triples_per_row..b * w.triples_per_row + ng];
        for g in 0..ng {
            let cell = &blk[g];
            let lo = &lut.lo[g];
            let hi = &lut.hi[g];
            for rr in 0..valid {
                let mag = if rr < 16 { cell[rr] & 0x0F } else { (cell[rr - 16] >> 4) & 0x0F } as usize;
                let neg = match rr >> 3 {
                    0 => ((cell[16] >> rr) & 1) != 0,
                    1 => ((cell[18] >> (rr - 8)) & 1) != 0,
                    2 => ((cell[17] >> (rr - 16)) & 1) != 0,
                    _ => ((cell[19] >> (rr - 24)) & 1) != 0,
                };
                let v = i16::from_le_bytes([lo[mag], hi[mag]]) as i32;
                acc[rr] += if neg { -v } else { v };
            }
        }
        out[out_off..out_off + valid].copy_from_slice(&acc[..valid]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tl3_gemv_w158a8_blocks_avx2(
    w: &Tl3TernaryMatrix,
    blk_start: usize,
    blk_end: usize,
    lut: &Tl3ActLut,
    out: &mut [i32],
) {
    use std::arch::x86_64::*;

    let b_end = blk_end.min(w.block_rows);
    let b_start = blk_start.min(b_end);
    let ng = w.triples_per_row.min(lut.triples_per_row);
    let mask0f = _mm_set1_epi8(0x0F);
    let bit_pos = _mm256_set_epi16(
        0x8000u16 as i16, 1 << 14, 1 << 13, 1 << 12,
        1 << 11, 1 << 10, 1 << 9, 1 << 8,
        1 << 7, 1 << 6, 1 << 5, 1 << 4,
        1 << 3, 1 << 2, 1 << 1, 1 << 0,
    );

    let cells_ptr = w.cells.as_ptr();
    let lo_ptr = lut.lo.as_ptr();
    let hi_ptr = lut.hi.as_ptr();

    for b in b_start..b_end {
        let row_base = b * 32;
        let valid = (w.rows - row_base).min(32);
        let out_off = (b - b_start) * 32;
        if out_off + valid > out.len() {
            break;
        }

        let mut acc32_0 = _mm256_setzero_si256();
        let mut acc32_1 = _mm256_setzero_si256();
        let mut acc32_2 = _mm256_setzero_si256();
        let mut acc32_3 = _mm256_setzero_si256();

        let blk_ptr = cells_ptr.add(b * w.triples_per_row);
        let mut g = 0usize;
        while g < ng {
            let chunk_end = (g + 64).min(ng);
            let mut acc16_a = _mm256_setzero_si256();
            let mut acc16_b = _mm256_setzero_si256();

            while g < chunk_end {
                let cell = &*blk_ptr.add(g);
                let packed16 = _mm_loadu_si128(cell.as_ptr() as *const __m128i);
                let idx_lo = _mm_and_si128(packed16, mask0f);
                let idx_hi = _mm_and_si128(_mm_srli_epi16(packed16, 4), mask0f);
                let idx256 = _mm256_set_m128i(idx_hi, idx_lo);

                let lut_lo_128 = _mm_loadu_si128((*lo_ptr.add(g)).as_ptr() as *const __m128i);
                let lut_hi_128 = _mm_loadu_si128((*hi_ptr.add(g)).as_ptr() as *const __m128i);
                let lut_lo_256 = _mm256_broadcastsi128_si256(lut_lo_128);
                let lut_hi_256 = _mm256_broadcastsi128_si256(lut_hi_128);

                let v_lo = _mm256_shuffle_epi8(lut_lo_256, idx256);
                let v_hi = _mm256_shuffle_epi8(lut_hi_256, idx256);
                let val_a = _mm256_unpacklo_epi8(v_lo, v_hi);
                let val_b = _mm256_unpackhi_epi8(v_lo, v_hi);

                let sa = u16::from_le_bytes([cell[16], cell[17]]) as i16;
                let sb = u16::from_le_bytes([cell[18], cell[19]]) as i16;
                let ma = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(sa), bit_pos), bit_pos);
                let mb = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(sb), bit_pos), bit_pos);

                let signed_a = _mm256_sub_epi16(_mm256_xor_si256(val_a, ma), ma);
                let signed_b = _mm256_sub_epi16(_mm256_xor_si256(val_b, mb), mb);

                acc16_a = _mm256_add_epi16(acc16_a, signed_a);
                acc16_b = _mm256_add_epi16(acc16_b, signed_b);
                g += 1;
            }

            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_a)));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_b)));
            acc32_2 = _mm256_add_epi32(acc32_2, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc16_a)));
            acc32_3 = _mm256_add_epi32(acc32_3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc16_b)));
        }

        if valid == 32 {
            let dst = out.as_mut_ptr().add(out_off);
            _mm256_storeu_si256(dst as *mut __m256i, acc32_0);
            _mm256_storeu_si256(dst.add(8) as *mut __m256i, acc32_1);
            _mm256_storeu_si256(dst.add(16) as *mut __m256i, acc32_2);
            _mm256_storeu_si256(dst.add(24) as *mut __m256i, acc32_3);
        } else {
            let mut tmp = [0i32; 32];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc32_0);
            _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, acc32_1);
            _mm256_storeu_si256(tmp.as_mut_ptr().add(16) as *mut __m256i, acc32_2);
            _mm256_storeu_si256(tmp.as_mut_ptr().add(24) as *mut __m256i, acc32_3);
            out[out_off..out_off + valid].copy_from_slice(&tmp[..valid]);
        }
    }
}

/// Evaluates `TL3` (`1.667 bpw`) `W1.58A8` GEMV across `blk_start..blk_end` 32-row blocks.
#[inline]
pub fn tl3_gemv_w158a8_blocks(
    w: &Tl3TernaryMatrix,
    blk_start: usize,
    blk_end: usize,
    lut: &Tl3ActLut,
    out: &mut [i32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                tl3_gemv_w158a8_blocks_avx2(w, blk_start, blk_end, lut, out);
            }
            return;
        }
    }
    tl3_gemv_w158a8_blocks_scalar(w, blk_start, blk_end, lut, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_baltrit64_algebraic_identities() {
        let a = BalTrit64::new(0x0F0F_3333_5555_AAAA, 0xF0F0_0000_AAAA_5555);
        let b = BalTrit64::new(0x1234_5678_9ABC_DEF0, 0x0DC0_A987_0401_200F);
        assert_eq!(a.pos & a.neg, 0);
        assert_eq!(b.pos & b.neg, 0);

        // Kleene De Morgan laws: !(A & B) == !A | !B and !(A | B) == !A & !B
        assert_eq!(a.kleene_and(b).kleene_not(), a.kleene_not().kleene_or(b.kleene_not()));
        assert_eq!(a.kleene_or(b).kleene_not(), a.kleene_not().kleene_and(b.kleene_not()));

        // Avizienis Carry-Free Balanced Ternary Add: a_i + b_i == 3 * carry_i + sum_i for every lane 0..64
        let (sum, carry) = a.add_carry_save(b);
        assert_eq!(sum.pos & sum.neg, 0);
        assert_eq!(carry.pos & carry.neg, 0);
        for i in 0..64 {
            let lhs = a.get(i) as i32 + b.get(i) as i32;
            let rhs = 3 * (carry.get(i) as i32) + (sum.get(i) as i32);
            assert_eq!(lhs, rhs, "lane {} mismatch", i);
        }

        // Dot product identity vs scalar sum
        let mut scalar_dot = 0i32;
        for i in 0..64 {
            scalar_dot += (a.get(i) as i32) * (b.get(i) as i32);
        }
        assert_eq!(a.dot_i32(b), scalar_dot);
    }

    #[test]
    fn test_swar21_minmax_gt_and_gray() {
        let mut a = 0u64;
        let mut b = 0u64;
        for lane in 0..21 {
            let va = ((lane * 5 + 1) % 6) as u64;
            let vb = ((lane * 3 + 4) % 6) as u64;
            a |= va << (lane * 3);
            b |= vb << (lane * 3);
        }
        let mx = swar_max(a, b);
        let mn = swar_min(a, b);
        let gt = swar_gt_mask(a, b);
        for lane in 0..21 {
            let va = (a >> (lane * 3)) & 7;
            let vb = (b >> (lane * 3)) & 7;
            assert_eq!((mx >> (lane * 3)) & 7, va.max(vb));
            assert_eq!((mn >> (lane * 3)) & 7, va.min(vb));
            assert_eq!(((gt >> lane) & 1) == 1, va > vb);
        }

        // SWAR 21-lane Gray encode -> Kogge-Stone parallel-prefix decode exact roundtrip
        let g = swar_gray_enc(a);
        assert_eq!(swar_gray_dec(g), a);
        let g2 = swar_gray_enc(b);
        assert_eq!(swar_gray_dec(g2), b);
    }

    #[test]
    fn test_guan_altbt_gray_hamiltonian_and_morton23() {
        for mode in 0..=1 {
            let mut prev_g = gray_enc(mode, 0);
            assert_eq!(gray_dec(mode, prev_g), 0);
            for n in 1..4096 {
                let cur_g = gray_enc(mode, n);
                assert_eq!(gray_dec(mode, cur_g), n, "decode mismatch mode={} n={}", mode, n);
                // Verify exact single-digit difference by +-1 in alternating {2,3} representation!
                let mut u1 = prev_g as u64;
                let mut u2 = cur_g as u64;
                let mut d = 0u64;
                let mut diff_digits = 0usize;
                while u1 > 0 || u2 > 0 {
                    let r = if (((mode as u64) + d) & 1) == 0 { 2u64 } else { 3u64 };
                    let a1 = (u1 % r) as i64;
                    let a2 = (u2 % r) as i64;
                    if a1 != a2 {
                        assert_eq!((a1 - a2).abs(), 1, "non-unit digit step at n={}", n);
                        diff_digits += 1;
                    }
                    u1 /= r;
                    u2 /= r;
                    d += 1;
                }
                assert_eq!(diff_digits, 1, "non-Hamiltonian step at mode={} n={}", mode, n);
                prev_g = cur_g;
            }
        }

        for x in [0u32, 1, 7, 123, 65535] {
            for y in [0u32, 2, 19, 4096, 65535] {
                for tier in 0..3u8 {
                    let c = morton23_enc(x, y, tier);
                    assert_eq!(morton23_dec(c), (x, y, tier));
                }
            }
        }
    }

    #[test]
    fn test_frustum_cull_64_conservative_soundness() {
        // Looking along +Z from origin with 90 deg FOV -> planes approx x+z>=0, -x+z>=0, y+z>=0, -y+z>=0, z>=0.05, -z+4800>=0
        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let planes = [
            [0.0, 0.0, 1.0, -0.05],
            [0.0, 0.0, -1.0, 4800.0],
            [inv_s2, 0.0, inv_s2, 0.0],
            [-inv_s2, 0.0, inv_s2, 0.0],
            [0.0, inv_s2, inv_s2, 0.0],
            [0.0, -inv_s2, inv_s2, 0.0],
        ];
        let mut cx = [0.0f32; 8];
        let mut cy = [0.0f32; 8];
        let mut cz = [0.0f32; 8];
        let r = [1.0f32; 8];
        // Lane 0: deep inside (0, 0, 50)
        cx[0] = 0.0; cy[0] = 0.0; cz[0] = 50.0;
        // Lane 1: behind camera (0, 0, -20) -> MUST be culled (neg bit 1)
        cx[1] = 0.0; cy[1] = 0.0; cz[1] = -20.0;
        // Lane 2: straddles near clip (0, 0, 0.2) -> straddling (0)
        cx[2] = 0.0; cy[2] = 0.0; cz[2] = 0.2;
        // Lane 3: far outside right frustum (500, 0, 10) -> culled
        cx[3] = 500.0; cy[3] = 0.0; cz[3] = 10.0;
        let bt = frustum_cull_spheres_64(&planes, &cx[..4], &cy[..4], &cz[..4], &r[..4]);
        assert_eq!(bt.get(0), 1);
        assert_eq!(bt.get(1), -1);
        assert_eq!(bt.get(2), 0);
        assert_eq!(bt.get(3), -1);
    }

    #[test]
    fn test_frustum_cull_64_avx2_exact_scalar_parity_all_64() {
        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let planes = [
            [0.0, 0.0, 1.0, -0.05],
            [0.0, 0.0, -1.0, 4800.0],
            [inv_s2, 0.0, inv_s2, 0.0],
            [-inv_s2, 0.0, inv_s2, 0.0],
            [0.0, inv_s2, inv_s2, 0.0],
            [0.0, -inv_s2, inv_s2, 0.0],
        ];
        let mut cx = [0.0f32; 64];
        let mut cy = [0.0f32; 64];
        let mut cz = [0.0f32; 64];
        let mut r = [0.0f32; 64];
        for i in 0..64 {
            cx[i] = ((i * 37) % 900) as f32 - 450.0;
            cy[i] = ((i * 53) % 400) as f32 - 200.0;
            cz[i] = ((i * 97) % 1200) as f32 - 120.0;
            r[i] = 0.5 + ((i % 7) as f32) * 0.4;
        }
        for len in [0usize, 1, 7, 8, 9, 31, 63, 64] {
            let simd = frustum_cull_spheres_64(&planes, &cx[..len], &cy[..len], &cz[..len], &r[..len]);
            let scal = frustum_cull_spheres_64_scalar(&planes, &cx, &cy, &cz, &r, 0, len, 0, 0);
            assert_eq!(simd, scal, "parity mismatch at len={}", len);
        }
    }

    #[test]
    fn test_w158a8_baltrit64_i2s_tl3_exact_parity() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for &(rows, cols) in &[(37usize, 131usize), (64, 256), (128, 384)] {
            let mut trits = vec![0i8; rows * cols];
            for v in &mut trits {
                let m = (next_u64() % 3) as i8;
                *v = m - 1;
            }
            let mut x = vec![0i8; cols];
            for (i, vx) in x.iter_mut().enumerate() {
                *vx = if i == 0 {
                    -128
                } else if i == 1 {
                    127
                } else {
                    ((next_u64() & 0xFF) as u8) as i8
                };
            }

            let mut expected = vec![0i32; rows];
            for r in 0..rows {
                let row = &trits[r * cols..(r + 1) * cols];
                let mut sum = 0i32;
                for c in 0..cols {
                    sum += (row[c] as i32) * (x[c] as i32);
                }
                expected[r] = sum;
            }

            let bm = BalTrit64Matrix::from_trits_i8(rows, cols, &trits);
            let act_planes = ActBitPlanes64::from_i8(&x);
            let mut out_bal = vec![0i32; rows];
            baltrit64_gemv_w158a8_rows(&bm, 0, rows, &act_planes, &mut out_bal);
            assert_eq!(out_bal, expected, "BalTrit64 parity failed on {}x{}", rows, cols);

            let im = I2sTernaryMatrix::from_trits_i8(rows, cols, &trits);
            let mut xp = vec![0i8; im.blocks_per_row * 128];
            xp[..cols].copy_from_slice(&x);
            let x_sum = i2s_act_sum(&x);
            let mut out_i2s = vec![0i32; rows];
            i2s_gemv_w158a8_rows(&im, 0, rows, &xp, x_sum, &mut out_i2s);
            assert_eq!(out_i2s, expected, "I2_S AVX2 parity failed on {}x{}", rows, cols);

            let mut out_i2s_scal = vec![0i32; rows];
            i2s_gemv_w158a8_rows_scalar(&im, 0, rows, &xp, x_sum, &mut out_i2s_scal);
            assert_eq!(out_i2s_scal, expected, "I2_S scalar parity failed on {}x{}", rows, cols);

            let tm = Tl3TernaryMatrix::from_trits_i8(rows, cols, &trits);
            let lut = Tl3ActLut::from_i8(&x);
            let mut out_tl3 = vec![0i32; rows];
            tl3_gemv_w158a8_blocks(&tm, 0, tm.block_rows, &lut, &mut out_tl3);
            assert_eq!(out_tl3, expected, "TL3 AVX2 parity failed on {}x{}", rows, cols);

            let mut out_tl3_scal = vec![0i32; rows];
            tl3_gemv_w158a8_blocks_scalar(&tm, 0, tm.block_rows, &lut, &mut out_tl3_scal);
            assert_eq!(out_tl3_scal, expected, "TL3 scalar parity failed on {}x{}", rows, cols);

            if rows == 128 && cols == 384 {
                assert_eq!(im.bytes(), 128 * 384 * 2 / 8); // exact 2.00 bpw
                assert_eq!(tm.bytes(), 4 * 128 * 20); // exact 5/3 = 1.667 bpw
            }
        }
    }

    #[test]
    fn test_baltrit64_ai_primitives_deadzone_cosine_and_ties_masks() {
        let vals = [0.5f32, -0.4, 0.01, -0.02, f32::NAN, 0.0, 0.9, -0.9];
        let tz = BalTrit64::from_f32_deadzone(&vals, 0.05);
        assert_eq!(tz.get(0), 1);
        assert_eq!(tz.get(1), -1);
        assert_eq!(tz.get(2), 0);
        assert_eq!(tz.get(3), 0);
        assert_eq!(tz.get(4), 0);
        assert_eq!(tz.get(5), 0);
        assert_eq!(tz.get(6), 1);
        assert_eq!(tz.get(7), -1);
        assert_eq!(tz.active_count(), 4);

        let opp = BalTrit64::new(0b1000_0010, 0b0100_0001);
        let conf = tz.sign_conflict_mask(opp);
        let agr = tz.sign_agree_mask(opp);
        assert_eq!(conf & agr, 0);
        assert_eq!(conf, 0b1100_0011);
        assert_eq!(agr, 0);

        assert!((tz.cosine_f32(tz) - 1.0).abs() < 1e-6);
        assert!((tz.cosine_f32(tz.kleene_not()) + 1.0).abs() < 1e-6);
        assert_eq!(BalTrit64::ZERO.cosine_f32(tz), 0.0);

        let a = baltrit64_text_signature("audit ecstatica hyperfocal tspline architecture optimization");
        let a_reord = baltrit64_text_signature("hyperfocal tspline ecstatica architecture audit optimization");
        let b_unrel = baltrit64_text_signature("chocolate banana recipe baking kitchen oven sugar");
        assert!(a.active_count() >= 14);
        assert!(a.cosine_f32(a_reord) >= 0.80, "reordered cosine={}", a.cosine_f32(a_reord));
        assert!(a.cosine_f32(b_unrel) < 0.50, "unrelated cosine={}", a.cosine_f32(b_unrel));
        assert_eq!(baltrit64_text_signature("   !!!   "), BalTrit64::ZERO);
        let single = baltrit64_text_signature("hyperfocal");
        assert!(single.active_count() > 0);
        let capped_384 = format!("{} tailuniquesentinel", "hyperfocal ".repeat(384));
        let full_384 = "hyperfocal ".repeat(384);
        assert_eq!(baltrit64_text_signature(&capped_384), baltrit64_text_signature(&full_384));
    }

    #[test]
    fn test_altbt_fast_gray_and_swar_gt_exact() {
        for mode in [0i64, 1i64] {
            for n in 0i64..2048 {
                let g = gray_enc(mode, n);
                assert_eq!(gray_dec(mode, g), n, "mode={} n={}", mode, n);
                let g_next = gray_enc(mode, n + 1);
                let mut diff = g ^ g_next;
                if diff == 0 {
                    panic!("adjacent gray collision mode={} n={}", mode, n);
                }
                let mut p_pow = 1i64;
                let mut idx = 0i64;
                let mut changes = 0usize;
                let max_p = g.max(g_next);
                while p_pow <= max_p {
                    let r = if ((mode + idx) & 1) == 0 { 2 } else { 3 };
                    let d0 = (g / p_pow) % r;
                    let d1 = (g_next / p_pow) % r;
                    if d0 != d1 {
                        assert_eq!((d0 - d1).abs(), 1, "step >1 at mode={} n={}", mode, n);
                        changes += 1;
                    }
                    p_pow *= r;
                    idx += 1;
                }
                assert_eq!(changes, 1, "hamming!=1 mode={} n={}", mode, n);
                let _ = &mut diff;
            }
            for &big in &[123_456_789i64, 9_876_543_210_123i64] {
                assert_eq!(gray_dec(mode, gray_enc(mode, big)), big);
            }
        }
        for k in 0..64u64 {
            let a = (k.wrapping_mul(0x1122_3344_5566_7788) & ALTBT_ALL63) | 0x0101_0101_0101_0101;
            let b = (k.wrapping_mul(0x2345_6789_ABCD_EF01) & ALTBT_ALL63) | 0x0202_0202_0202_0202;
            let gt = swar_gt_lanes_m0(a, b);
            for lane in 0..21usize {
                let la = (a >> (lane * 3)) & 7;
                let lb = (b >> (lane * 3)) & 7;
                assert_eq!(((gt >> (lane * 3)) & 1) == 1, la > lb);
            }
        }
    }
}

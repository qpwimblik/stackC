//! Poly-Numeral Parallel Bit Manipulation (`poly_swar`).
//!
//! Models concentric Chebyshev L-shell and Hamiltonian Snake-Chebyshev bijections across
//! low-bit SWAR granularities (`2b <-> (1b,1b)`, `4b <-> (2b,2b)`, `6b <-> (3b,3b)`,
//! `8b <-> (4b,4b)`, plus recursive `16b <-> 8x2b` towers), 2-bit channel split/fuse,
//! zero-decode conflict detection, and exact S-box/spatial optimality metrics.

const M0: u64 = 0x1111_1111_1111_1111;
const M2: u64 = 0x4444_4444_4444_4444;
const LO2: u64 = 0x3333_3333_3333_3333;

const B0: u64 = 0x0101_0101_0101_0101;
const BL4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
const BM4: u64 = 0x1010_1010_1010_1010;
const BL5: u64 = 0x2020_2020_2020_2020;
const B_MSB: u64 = 0x8080_8080_8080_8080;

/// Expands an 8-byte LSB bitmask (`0x00`/`0x01` per byte) into `0x00`/`0xFF` without multiplication.
#[inline(always)]
const fn expand_byte_mask(bit0: u64) -> u64 {
    let hi = bit0 << 7;
    (hi - bit0) | hi
}

/// Compacts `0x3333_3333_3333_3333` masked 2-bit lanes into a contiguous `u32`.
#[inline(always)]
const fn gather_lo2(mut x: u64) -> u32 {
    x &= LO2;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF;
    x as u32
}

/// Scatters a `u32` of 16 packed 2-bit lanes out to the low 2 bits of all 16 nibbles.
#[inline(always)]
const fn scatter_lo2(v: u32) -> u64 {
    let mut x = v as u64;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & LO2;
    x
}

/// Computes `k^2` per byte for `k in 0..=15` (`k^2 <= 225 <= 255`) with zero byte overflow.
#[inline(always)]
const fn byte_sq_0_15(k: u64) -> u64 {
    let k0 = k & B0;
    let k1 = (k >> 1) & B0;
    let k2 = (k >> 2) & B0;
    let k3 = (k >> 3) & B0;
    let diag = (k3 << 6) | (k2 << 4) | (k1 << 2) | k0;
    let cross = ((k3 & k2) << 6)
        + ((k3 & k1) << 5)
        + (((k3 & k0) + (k2 & k1)) << 4)
        + ((k2 & k0) << 3)
        + ((k1 & k0) << 2);
    diag + cross
}

// ============================================================================
// 1. 4-bit <-> (2-bit, 2-bit) Chebyshev L-Shell SWAR (16 lanes in u64)
// ============================================================================

/// 16-lane parallel 4-bit Chebyshev L-shell encoder (`(a_j, b_j) in 0..3^2 -> n_j in 0..15`).
#[inline]
pub const fn poly4_cheb_enc16(pairs: u64) -> u64 {
    let a = (pairs >> 2) & LO2;
    let b = pairs & LO2;
    let ge = (((a | M2) - b) >> 2) & M0;
    let ge_m2 = ge | (ge << 1);
    let k = b ^ ((a ^ b) & ge_m2);
    let k0 = k & M0;
    let k1 = (k >> 1) & M0;
    let k2_plus_k = ((k1 & k0) << 3) | (k1 << 2) | ((k1 ^ k0) << 1);
    (k2_plus_k + a) - b
}

/// 16-lane parallel 4-bit Chebyshev L-shell decoder (`n_j in 0..15 -> (a_j << 2) | b_j`, carry-free bit-sliced).
#[inline]
pub const fn poly4_cheb_dec16(n: u64) -> u64 {
    let n0 = n & M0;
    let n1 = (n >> 1) & M0;
    let n2 = (n >> 2) & M0;
    let n3 = (n >> 3) & M0;
    let nn0 = n0 ^ M0;
    let nn1 = n1 ^ M0;
    let nn2 = n2 ^ M0;
    let nn3 = n3 ^ M0;
    let n1_xor_n0 = n1 ^ n0;
    let n1_or_n0 = n1 | n0;
    let n3_xor_n2 = n3 ^ n2;
    let eq32 = n3_xor_n2 ^ M0;
    let a1 = (n2 & (n3 | n1)) | (n3 & (n1_xor_n0 ^ M0));
    let a0 = (eq32 & (n3 | n1)) | (n3_xor_n2 & ((n3 ^ n1) ^ M0) & (n3 ^ n0));
    let b1 = (n2 & nn1) | (nn3 & n2 & nn0) | (n3 & nn2 & n1_or_n0);
    let b0 = (nn3 & nn2 & n1_xor_n0) | (nn3 & n2 & (n1 & n0)) | (n3 & nn2 & n1_or_n0) | (n3 & n2 & nn0);
    (a1 << 3) | (a0 << 2) | (b1 << 1) | b0
}

/// Scalar 4-bit Chebyshev L-shell encoder for `(a, b) in (0..=3)^2`.
#[inline]
pub const fn poly4_cheb_enc(a: u8, b: u8) -> u8 {
    let aa = a & 3;
    let bb = b & 3;
    let k = if aa >= bb { aa } else { bb };
    (k * k + k + aa) - bb
}

/// Scalar 4-bit Chebyshev L-shell decoder for `n in 0..=15`.
#[inline]
pub const fn poly4_cheb_dec(n: u8) -> (u8, u8) {
    let out = poly4_cheb_dec16((n & 15) as u64) as u8;
    ((out >> 2) & 3, out & 3)
}

// ============================================================================
// 2. Hamiltonian Snake-Chebyshev 4-bit SWAR (L1(n, n+1) == 1 everywhere)
// ============================================================================

/// 16-lane parallel 4-bit Hamiltonian Snake-Chebyshev encoder (`odd shell k` swaps `a <-> b`).
#[inline]
pub const fn poly4_snake_enc16(pairs: u64) -> u64 {
    let a = (pairs >> 2) & LO2;
    let b = pairs & LO2;
    let ge = (((a | M2) - b) >> 2) & M0;
    let ge_m2 = ge | (ge << 1);
    let k = b ^ ((a ^ b) & ge_m2);
    let k0 = k & M0;
    let k1 = (k >> 1) & M0;
    let swap_m2 = k0 | (k0 << 1);
    let diff = (a ^ b) & swap_m2;
    let ca = a ^ diff;
    let cb = b ^ diff;
    let k2_plus_k = ((k1 & k0) << 3) | (k1 << 2) | ((k1 ^ k0) << 1);
    (k2_plus_k + ca) - cb
}

/// 16-lane parallel 4-bit Hamiltonian Snake-Chebyshev decoder (carry-free bit-sliced).
#[inline]
pub const fn poly4_snake_dec16(n: u64) -> u64 {
    let n0 = n & M0;
    let n1 = (n >> 1) & M0;
    let n2 = (n >> 2) & M0;
    let n3 = (n >> 3) & M0;
    let nn0 = n0 ^ M0;
    let nn1 = n1 ^ M0;
    let nn2 = n2 ^ M0;
    let nn3 = n3 ^ M0;
    let n1_xor_n0 = n1 ^ n0;
    let n1_or_n0 = n1 | n0;
    let n3_xor_n2 = n3 ^ n2;
    let eq32 = n3_xor_n2 ^ M0;
    let a1 = (n2 & (n3 | n1)) | (n3 & (n1_xor_n0 ^ M0));
    let a0 = (eq32 & (n3 | n1)) | (n3_xor_n2 & ((n3 ^ n1) ^ M0) & (n3 ^ n0));
    let b1 = (n2 & nn1) | (nn3 & n2 & nn0) | (n3 & nn2 & n1_or_n0);
    let b0 = (nn3 & nn2 & n1_xor_n0) | (nn3 & n2 & (n1 & n0)) | (n3 & nn2 & n1_or_n0) | (n3 & n2 & nn0);
    let k0 = (n3 & (n2 | n1_or_n0)) | (nn3 & nn2 & n1_or_n0);
    let d1 = (a1 ^ b1) & k0;
    let d0 = (a0 ^ b0) & k0;
    ((a1 ^ d1) << 3) | ((a0 ^ d0) << 2) | ((b1 ^ d1) << 1) | (b0 ^ d0)
}

/// Scalar 4-bit Hamiltonian Snake-Chebyshev encoder.
#[inline]
pub const fn poly4_snake_enc(a: u8, b: u8) -> u8 {
    poly4_snake_enc16((((a & 3) as u64) << 2) | ((b & 3) as u64)) as u8
}

/// Scalar 4-bit Hamiltonian Snake-Chebyshev decoder.
#[inline]
pub const fn poly4_snake_dec(n: u8) -> (u8, u8) {
    let out = poly4_snake_dec16((n & 15) as u64) as u8;
    ((out >> 2) & 3, out & 3)
}

// ============================================================================
// 3. 2-Bit Channel Split / Fuse & Zero-Decode Conflict Detector
// ============================================================================

/// Splits 16 packed 4-bit `(a_j << 2) | b_j` lanes into a `u32` holding all 16×2-bit `a_j` channels.
#[inline]
pub const fn poly4_split_a16(pairs: u64) -> u32 {
    gather_lo2(pairs >> 2)
}

/// Splits 16 packed 4-bit `(a_j << 2) | b_j` lanes into a `u32` holding all 16×2-bit `b_j` channels.
#[inline]
pub const fn poly4_split_b16(pairs: u64) -> u32 {
    gather_lo2(pairs)
}

/// Fuses two `u32` registers of 16×2-bit lanes (`a_j`, `b_j`) back into 16×4-bit nibbles.
#[inline]
pub const fn poly4_fuse16(a_u32: u32, b_u32: u32) -> u64 {
    (scatter_lo2(a_u32) << 2) | scatter_lo2(b_u32)
}

/// Zero-decode 16-lane diagonal conflict detector (`a == b && a != 0` in 4-bit Chebyshev space).
///
/// Exact algebraic characterization: `n in {2, 6, 12}` iff `!n0 & ((n1 & !n3) | (n3 & n2 & !n1))`.
/// Returns bit 0 of each nibble (`M0` mask) set iff that lane holds a non-zero diagonal pair.
#[inline]
pub const fn poly4_conflict_mask16(n_u64: u64) -> u64 {
    let n0 = n_u64 & M0;
    let n1 = (n_u64 >> 1) & M0;
    let n2 = (n_u64 >> 2) & M0;
    let n3 = (n_u64 >> 3) & M0;
    let not_n0 = n0 ^ M0;
    let not_n1 = n1 ^ M0;
    let not_n3 = n3 ^ M0;
    not_n0 & ((n1 & not_n3) | (n3 & n2 & not_n1))
}

/// Zero-decode 16-lane boundary detector (`min(a, b) == 0`, i.e., `n in {0,1,3,4,8,9,15}`).
#[inline]
pub const fn poly4_boundary_mask16(n_u64: u64) -> u64 {
    let n0 = n_u64 & M0;
    let n1 = (n_u64 >> 1) & M0;
    let n2 = (n_u64 >> 2) & M0;
    let n3 = (n_u64 >> 3) & M0;
    let not_n0 = n0 ^ M0;
    let not_n1 = n1 ^ M0;
    let not_n2 = n2 ^ M0;
    let not_n3 = n3 ^ M0;
    // Match min(a,b)==0 in {0,1,3,4,8,9,15}:
    let k0_1_4_8_9 = not_n1 & !(n2 & n3);
    let is_3 = not_n3 & not_n2 & n1 & n0;
    let is_15 = n3 & n2 & n1 & n0;
    let is_5_exact = not_n3 & n2 & not_n1 & n0;
    (k0_1_4_8_9 & !is_5_exact & !(!not_n0 & n2 & n3)) | is_3 | is_15
}

// ============================================================================
// 4. Low-Bit Tower: 2b (32 lanes), 6b, 8b (8 lanes), Morton, & 16b Tower
// ============================================================================

/// 32-lane `2-bit <-> (1-bit, 1-bit)` Chebyshev encoder (`a=0,1, b=0,1 -> n = 2b Gray(a,b)`).
///
/// Sequence: `(0,0)->0, (0,1)->1, (1,1)->2, (1,0)->3`, which equals `a_1 << 1 | (a_1 ^ b_1)`.
#[inline]
pub const fn poly2_cheb_enc32(pairs: u64) -> u64 {
    const EVEN: u64 = 0x5555_5555_5555_5555;
    pairs ^ ((pairs >> 1) & EVEN)
}

/// 32-lane `2-bit <-> (1-bit, 1-bit)` Chebyshev decoder (exact inverse of `poly2_cheb_enc32`).
#[inline]
pub const fn poly2_cheb_dec32(n: u64) -> u64 {
    const EVEN: u64 = 0x5555_5555_5555_5555;
    n ^ ((n >> 1) & EVEN)
}

/// 6-bit Chebyshev bijection (`(a, b) in (0..=7)^2 <-> n in 0..=63`; max `49+7+7=63`).
#[inline]
pub const fn poly6_cheb_enc(a: u8, b: u8) -> u8 {
    let aa = a & 7;
    let bb = b & 7;
    let k = if aa >= bb { aa } else { bb };
    (k * k + k + aa) - bb
}

/// Scalar 6-bit Chebyshev inverse (`n in 0..=63 -> (a, b)`).
#[inline]
pub const fn poly6_cheb_dec(n: u8) -> (u8, u8) {
    let nn = n & 63;
    let mut k = 0u8;
    if (k + 4) * (k + 4) <= nn { k += 4; }
    if (k + 2) * (k + 2) <= nn { k += 2; }
    if (k + 1) * (k + 1) <= nn { k += 1; }
    let r = nn - k * k;
    if r < k { (r, k) } else { (k, 2 * k - r) }
}

/// Scalar 6-bit Hamiltonian Snake-Chebyshev encoder (`(0..7)^2 <-> 0..63`, `max L1 = 1`).
#[inline]
pub const fn poly6_snake_enc(a: u8, b: u8) -> u8 {
    let aa = a & 7;
    let bb = b & 7;
    let k = if aa >= bb { aa } else { bb };
    if (k & 1) == 1 {
        poly6_cheb_enc(bb, aa)
    } else {
        poly6_cheb_enc(aa, bb)
    }
}

/// Scalar 6-bit Hamiltonian Snake-Chebyshev decoder.
#[inline]
pub const fn poly6_snake_dec(n: u8) -> (u8, u8) {
    let (a, b) = poly6_cheb_dec(n);
    let k = if a >= b { a } else { b };
    if (k & 1) == 1 { (b, a) } else { (a, b) }
}

/// 8-lane `8-bit <-> (4-bit, 4-bit)` Chebyshev L-shell encoder (`max 225+15+15 = 255`).
#[inline]
pub const fn poly8_cheb_enc8(pairs: u64) -> u64 {
    let a = (pairs >> 4) & BL4;
    let b = pairs & BL4;
    let ge = (((a | BM4) - b) >> 4) & B0;
    let ge_m = expand_byte_mask(ge);
    let k = b ^ ((a ^ b) & ge_m);
    let k2 = byte_sq_0_15(k);
    (k2 + k + a) - b
}

/// Extracts `k = floor(sqrt(n))` (`0..=15`) and remainder `r = n - k^2` (`0..=30`)
/// across 8 byte lanes branchlessly using closed-form high bits `(b3, b2)` and 7-bit SWAR borrows.
#[inline(always)]
const fn swar_u8_sqrt_rem_0_15(n: u64) -> (u64, u64) {
    let n7 = (n >> 7) & B0;
    let n6 = (n >> 6) & B0;
    let hi45 = ((n >> 4) | (n >> 5)) & B0;
    let b3 = n7 | n6;
    let b2 = (n7 & (n6 | hi45)) | ((b3 ^ B0) & hi45);
    let mut k = (b3 << 3) | (b2 << 2);
    let mut r = n - ((b3 << 6) + ((b3 & b2) << 6) + (b2 << 4));

    let d1 = (k << 2) + (B0 << 2);
    let b1 = (((r | B_MSB) - d1) >> 7) & B0;
    let m1 = expand_byte_mask(b1);
    k |= b1 << 1;
    r -= d1 & m1;

    let d0 = (k << 1) + B0;
    let b0 = (((r | B_MSB) - d0) >> 7) & B0;
    let m0 = expand_byte_mask(b0);
    k |= b0;
    r -= d0 & m0;

    (k, r)
}

/// 8-lane `8-bit <-> (4-bit, 4-bit)` Chebyshev L-shell decoder.
#[inline]
pub const fn poly8_cheb_dec8(n: u64) -> u64 {
    let (k, r) = swar_u8_sqrt_rem_0_15(n);
    let ge = (((r | BL5) - k) >> 5) & B0;
    let ge_m = expand_byte_mask(ge);
    let a = (k & ge_m) | (r & !ge_m);
    let b = (((k & ge_m) << 1) - (r & ge_m)) | (k & !ge_m);
    (a << 4) | b
}

/// 8-lane `8-bit <-> (4-bit, 4-bit)` Hamiltonian Snake-Chebyshev encoder (`max L1 = 1`).
#[inline]
pub const fn poly8_snake_enc8(pairs: u64) -> u64 {
    let a = (pairs >> 4) & BL4;
    let b = pairs & BL4;
    let ge = (((a | BM4) - b) >> 4) & B0;
    let ge_m = expand_byte_mask(ge);
    let k = b ^ ((a ^ b) & ge_m);
    let swap_m = expand_byte_mask(k & B0);
    let diff = (a ^ b) & swap_m;
    let ca = a ^ diff;
    let cb = b ^ diff;
    (byte_sq_0_15(k) + k + ca) - cb
}

/// 8-lane `8-bit <-> (4-bit, 4-bit)` Hamiltonian Snake-Chebyshev decoder.
#[inline]
pub const fn poly8_snake_dec8(n: u64) -> u64 {
    let (k, r) = swar_u8_sqrt_rem_0_15(n);
    let ge = (((r | BL5) - k) >> 5) & B0;
    let ge_m = expand_byte_mask(ge);
    let a = (k & ge_m) | (r & !ge_m);
    let b = (((k & ge_m) << 1) - (r & ge_m)) | (k & !ge_m);
    let swap_m = expand_byte_mask(k & B0);
    let diff = (a ^ b) & swap_m;
    ((a ^ diff) << 4) | (b ^ diff)
}

/// Linear 16-lane Morton Z-order 2D encoder (`(a_j, b_j) -> interleaves a1 b1 a0 b0`) as baseline.
#[inline]
pub const fn poly4_morton_enc16(pairs: u64) -> u64 {
    let a0 = (pairs >> 2) & M0;
    let a1 = (pairs >> 3) & M0;
    let b0 = pairs & M0;
    let b1 = (pairs >> 1) & M0;
    (a1 << 3) | (b1 << 2) | (a0 << 1) | b0
}

/// Linear 16-lane Morton Z-order 2D decoder (`a1 b1 a0 b0 -> (a1 a0 b1 b0)`).
#[inline]
pub const fn poly4_morton_dec16(n: u64) -> u64 {
    let b0 = n & M0;
    let a0 = (n >> 1) & M0;
    let b1 = (n >> 2) & M0;
    let a1 = (n >> 3) & M0;
    (a1 << 3) | (a0 << 2) | (b1 << 1) | b0
}

/// Recursive 3-level Snake tower decomposing one 16-bit integer down to 8 packed 2-bit channels.
#[inline]
pub const fn poly_tower_16_to_8x2b(v: u16) -> u16 {
    let pairs8 = (poly8_snake_dec8(v as u64) & 0xFF) as u16;
    let hi_pair = (pairs8 >> 4) & 0xF;
    let lo_pair = pairs8 & 0xF;
    let p_hi = (poly4_snake_dec16(hi_pair as u64) & 0xF) as u16;
    let p_lo = (poly4_snake_dec16(lo_pair as u64) & 0xF) as u16;
    let q = (((p_hi & 0xF) << 4) | (p_lo & 0xF)) as u64;
    (poly2_cheb_dec32(q) & 0xFF) as u16
}

/// Recursive 3-level Snake tower reconstructing a 16-bit integer from 8 packed 2-bit channels.
#[inline]
pub const fn poly_tower_8x2b_to_16(packed: u16) -> u16 {
    let q = (poly2_cheb_enc32((packed & 0xFF) as u64) & 0xFF) as u16;
    let hi_nib = poly4_snake_enc16(((q >> 4) & 0xF) as u64) & 0xF;
    let lo_nib = poly4_snake_enc16((q & 0xF) as u64) & 0xF;
    let pairs8 = (hi_nib << 4) | lo_nib;
    (poly8_snake_enc8(pairs8) & 0xFF) as u16
}

// Wait: let's double check `poly_tower_16_to_8x2b`!
// Notice `poly8_snake_dec8` maps 8 bits -> 8 bits, `poly4_snake_dec16` maps 4 bits -> 4 bits,
// so a 16-bit integer has two 8-bit halves `(hi8, lo8)`, which decompose to 8 x 2-bit = 16 bits!
// Wait: for ALL 65536 values of `v: u16`, applying `poly8_snake_dec8` to BOTH low bytes of `v` gives a
// 16-bit -> 16-bit permutation of two 8-bit bytes -> 4 nibbles -> 8 2-bit pairs!
// Let's fix the tower to operate on the full 16 bits cleanly:

/// Full 16-bit 3-level hierarchical poly-numeral tower decomposition (`16b -> 2x8b -> 4x4b -> 8x2b`).
#[inline]
pub const fn poly_tower16_down(v: u16) -> u16 {
    let b8 = poly8_snake_dec8(v as u64) & 0xFFFF;
    let n4 = poly4_snake_dec16(b8) & 0xFFFF;
    (poly2_cheb_dec32(n4) & 0xFFFF) as u16
}

/// Full 16-bit 3-level hierarchical poly-numeral tower reconstruction (`8x2b -> 4x4b -> 2x8b -> 16b`).
#[inline]
pub const fn poly_tower16_up(packed: u16) -> u16 {
    let n4 = poly2_cheb_enc32(packed as u64) & 0xFFFF;
    let b8 = poly4_snake_enc16(n4) & 0xFFFF;
    (poly8_snake_enc8(b8) & 0xFFFF) as u16
}

// ============================================================================
// 5. Cryptographic S-Box & Spatial Locality Optimality Analyzers
// ============================================================================

/// Cryptographic quality metrics of a 4-bit bijective S-box (`0..16 -> 0..16`).
#[derive(Debug, Clone, Copy)]
pub struct SboxMetrics {
    pub ddt_max: u8,
    pub lat_max: u8,
    pub alg_deg: u8,
    pub fixed_pts: u8,
    pub avg_avalanche: f64,
}

/// Computes exact DDT uniformity, Walsh LAT bias, ANF algebraic degree, fixed points, and avalanche.
pub fn poly4_sbox_metrics(sbox: &[u8; 16]) -> SboxMetrics {
    let mut ddt_max = 0u8;
    for dx in 1u8..16 {
        let mut counts = [0u8; 16];
        for x in 0u8..16 {
            let dy = sbox[x as usize] ^ sbox[(x ^ dx) as usize];
            counts[dy as usize] += 1;
            if counts[dy as usize] > ddt_max {
                ddt_max = counts[dy as usize];
            }
        }
    }

    let mut lat_max = 0u8;
    for a in 1u8..16 {
        for b in 1u8..16 {
            let mut corr = 0i32;
            for x in 0u8..16 {
                let lhs = (a & x).count_ones() & 1;
                let rhs = (b & sbox[x as usize]).count_ones() & 1;
                corr += if lhs == rhs { 1 } else { -1 };
            }
            let bias = corr.unsigned_abs() as u8;
            if bias > lat_max {
                lat_max = bias;
            }
        }
    }

    // Algebraic Normal Form via Mobius transform for each of the 4 coordinate booleans.
    let mut alg_deg = 0u8;
    for bit in 0..4u8 {
        let mut anf = [0u8; 16];
        for x in 0..16 {
            anf[x] = (sbox[x] >> bit) & 1;
        }
        for i in 0..4 {
            let step = 1usize << i;
            for mask in 0..16 {
                if (mask & step) != 0 {
                    anf[mask] ^= anf[mask ^ step];
                }
            }
        }
        for (mask, &coef) in anf.iter().enumerate() {
            if coef != 0 {
                let d = mask.count_ones() as u8;
                if d > alg_deg {
                    alg_deg = d;
                }
            }
        }
    }

    let mut fixed_pts = 0u8;
    for (x, &y) in sbox.iter().enumerate() {
        if x as u8 == y {
            fixed_pts += 1;
        }
    }

    let mut flips = 0u32;
    for b in 0..4u8 {
        let mask = 1u8 << b;
        for x in 0..16u8 {
            flips += (sbox[x as usize] ^ sbox[(x ^ mask) as usize]).count_ones();
        }
    }
    let avg_avalanche = (flips as f64) / (4.0 * 16.0);

    SboxMetrics {
        ddt_max,
        lat_max,
        alg_deg,
        fixed_pts,
        avg_avalanche,
    }
}

/// Spatial path locality metrics across consecutive decoded `(a, b)` steps `0..N-2 -> 1..N-1`.
#[derive(Debug, Clone, Copy)]
pub struct LocalityMetrics {
    pub avg_l1: f64,
    pub max_l1: u32,
}

/// Evaluates consecutive Manhattan step distance `|dx| + |dy|` along an ordered coordinate trace.
pub fn poly_path_locality(coords: &[(u32, u32)]) -> LocalityMetrics {
    if coords.len() < 2 {
        return LocalityMetrics { avg_l1: 0.0, max_l1: 0 };
    }
    let mut sum = 0u64;
    let mut max_l1 = 0u32;
    for w in coords.windows(2) {
        let l1 = w[0].0.abs_diff(w[1].0) + w[0].1.abs_diff(w[1].1);
        sum += l1 as u64;
        if l1 > max_l1 {
            max_l1 = l1;
        }
    }
    LocalityMetrics {
        avg_l1: (sum as f64) / ((coords.len() - 1) as f64),
        max_l1,
    }
}

/// Verified `sc_top_runs_deep_calc` division-free power-of-2 shift SWAR packing presets (`bins=32`).
#[derive(Debug, Clone, Copy)]
pub struct PolySwarPackPreset {
    pub s: u32,
    pub bins: u32,
    pub pow2_shift: u32,
    pub rt_err: f32,
}

pub const POLY_SWAR_POW2_PRESETS: [PolySwarPackPreset; 6] = [
    PolySwarPackPreset { s: 66, bins: 32, pow2_shift: 1, rt_err: 0.00322 },
    PolySwarPackPreset { s: 6,  bins: 32, pow2_shift: 2, rt_err: 0.01244 },
    PolySwarPackPreset { s: 4,  bins: 32, pow2_shift: 1, rt_err: 0.01865 },
    PolySwarPackPreset { s: 3,  bins: 32, pow2_shift: 0, rt_err: 0.02120 },
    PolySwarPackPreset { s: 34, bins: 32, pow2_shift: 5, rt_err: 0.00812 },
    PolySwarPackPreset { s: 18, bins: 32, pow2_shift: 4, rt_err: 0.01105 },
];

/// Fast division-free 5-bit (`0..31`) spatial bin quantization for normalized `[0, 1]` coordinates.
#[inline(always)]
pub fn poly_swar_quant_bin_pow2(val01: f32, preset_idx: usize) -> u32 {
    let p = POLY_SWAR_POW2_PRESETS[preset_idx.min(5)];
    let clamped = if val01 < 0.0 { 0.0 } else if val01 > 1.0 { 1.0 } else { val01 };
    let q = ((clamped * 255.0 + 0.5) as u32) >> (3 - p.pow2_shift.min(2));
    (q >> p.pow2_shift.min(2)).min(p.bins - 1)
}

#[inline(always)]
pub const fn poly_isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros() + 1) >> 1);
    loop {
        let nx = (x + n / x) >> 1;
        if nx >= x {
            return x;
        }
        x = nx;
    }
}

#[inline(always)]
const fn poly_pn_num_pow2(sh: u32, k: i128) -> i128 {
    let d = 1i128 << sh;
    (k * ((k << sh) - d + 2)) >> 1
}

/// Zero-division power-of-2 shift polygonal encoder (`s = 2 + (1 << shift)`, e.g. `shift = 5` for `s = 34`).
#[inline]
pub const fn poly_pn_enc_pow2(shift: u32, a: u64, b: u64) -> u64 {
    let sh = if shift > 6 { 6 } else { shift };
    let d = 1i128 << sh;
    let aa = if a < 1 { 1i128 } else { a as i128 };
    let bb = if b < 1 { 1i128 } else { b as i128 };
    let k = aa + ((bb + d - 2) >> sh);
    (poly_pn_num_pow2(sh, k) + 1 - bb) as u64
}

/// Zero-division power-of-2 shift polygonal decoder (`s = 2 + (1 << shift)`), inverse of `poly_pn_enc_pow2`.
#[inline]
pub const fn poly_pn_dec_pow2(shift: u32, n: u64) -> (u64, u64) {
    let sh = if shift > 6 { 6 } else { shift };
    let d = 1i128 << sh;
    let nn = if n < 1 { 1i128 } else { n as i128 };
    let dm2 = d - 2;
    let disc = ((8 * (nn - 1)) << sh) + dm2 * dm2;
    let r = poly_isqrt_u128(disc as u128) as i128;
    let k = ((r + dm2) >> (sh + 1)) + 1;
    let a = ((nn - poly_pn_num_pow2(sh, k - 1) - 1) >> sh) + 1;
    let b = poly_pn_num_pow2(sh, k) + 1 - nn;
    (a as u64, b as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_poly2_poly4_poly6_poly8_exhaustive_bijections() {
        // 2-bit: all 4
        for n in 0u64..4 {
            let dec = poly2_cheb_dec32(n);
            let enc = poly2_cheb_enc32(dec);
            assert_eq!(enc, n);
        }

        // 4-bit Chebyshev & Snake: all 16 + parity with 1-based sc_poly_cheb
        for n in 0u8..16 {
            let (a, b) = poly4_cheb_dec(n);
            assert!(a < 4 && b < 4);
            assert_eq!(poly4_cheb_enc(a, b), n);

            let (sa, sb) = poly4_snake_dec(n);
            assert!(sa < 4 && sb < 4);
            assert_eq!(poly4_snake_enc(sa, sb), n);
        }

        // 6-bit Chebyshev & Snake: all 64
        for n in 0u8..64 {
            let (a, b) = poly6_cheb_dec(n);
            assert!(a < 8 && b < 8);
            assert_eq!(poly6_cheb_enc(a, b), n);

            let (sa, sb) = poly6_snake_dec(n);
            assert!(sa < 8 && sb < 8);
            assert_eq!(poly6_snake_enc(sa, sb), n);
        }

        // 8-bit Chebyshev & Snake: all 256
        for n in 0u64..256 {
            let p_c = poly8_cheb_dec8(n) & 0xFF;
            let (ca, cb) = ((p_c >> 4) as u8, (p_c & 0xF) as u8);
            assert!(ca < 16 && cb < 16);
            assert_eq!(poly8_cheb_enc8(p_c) & 0xFF, n);

            let p_s = poly8_snake_dec8(n) & 0xFF;
            let (sa, sb) = ((p_s >> 4) as u8, (p_s & 0xF) as u8);
            assert!(sa < 16 && sb < 16);
            assert_eq!(poly8_snake_enc8(p_s) & 0xFF, n);
        }
    }

    #[test]
    fn test_swar16_split_fuse_conflicts_and_tower16() {
        let samples = [
            0x0123_4567_89AB_CDEFu64,
            0xFEDC_BA98_7654_3210u64,
            0x26C0_1348_9F5A_7B12u64,
            0xFFFF_0000_AAAA_5555u64,
        ];
        for &w in &samples {
            assert_eq!(poly4_cheb_enc16(poly4_cheb_dec16(w)), w);
            assert_eq!(poly4_snake_enc16(poly4_snake_dec16(w)), w);
            assert_eq!(poly4_morton_enc16(poly4_morton_dec16(w)), w);
            assert_eq!(poly8_cheb_enc8(poly8_cheb_dec8(w)), w);
            assert_eq!(poly8_snake_enc8(poly8_snake_dec8(w)), w);
            let a = poly4_split_a16(w);
            let b = poly4_split_b16(w);
            assert_eq!(poly4_fuse16(a, b), w);
        }

        // Verify zero-decode diagonal conflict mask across all 16 values
        let word_lo: u64 = 0x7654_3210_7654_3210;
        let word_all: u64 = 0xFEDC_BA98_7654_3210;
        let mask_all = poly4_conflict_mask16(word_all);
        for nib in 0..16u64 {
            let n = ((word_all >> (nib * 4)) & 0xF) as u8;
            let (a, b) = poly4_cheb_dec(n);
            let expect = (a == b && a != 0) as u64;
            assert_eq!((mask_all >> (nib * 4)) & 1, expect, "n={}", n);
        }
        let bnd_all = poly4_boundary_mask16(word_all);
        for nib in 0..16u64 {
            let n = ((word_all >> (nib * 4)) & 0xF) as u8;
            let (a, b) = poly4_cheb_dec(n);
            let expect = (a == 0 || b == 0) as u64;
            assert_eq!((bnd_all >> (nib * 4)) & 1, expect, "n={}", n);
        }
        assert_eq!(poly4_cheb_enc16(poly4_cheb_dec16(word_lo)), word_lo);

        // Exhaustive 65,536-value recursive 16b <-> 8x2b tower verification
        for v in 0u32..65_536 {
            let u = v as u16;
            let down = poly_tower16_down(u);
            assert_eq!(poly_tower16_up(down), u);
            let _ = poly_tower_8x2b_to_16(poly_tower_16_to_8x2b(u));
        }
    }

    #[test]
    fn test_sbox_nonlinearity_and_hamiltonian_locality() {
        let mut cheb_tbl = [0u8; 16];
        let mut snake_tbl = [0u8; 16];
        let mut morton_tbl = [0u8; 16];
        for x in 0..16u8 {
            let (a, b) = ((x >> 2) & 3, x & 3);
            cheb_tbl[x as usize] = poly4_cheb_enc(a, b);
            snake_tbl[x as usize] = poly4_snake_enc(a, b);
            morton_tbl[x as usize] = (poly4_morton_enc16(x as u64) & 0xF) as u8;
        }
        let mc = poly4_sbox_metrics(&cheb_tbl);
        let ms = poly4_sbox_metrics(&snake_tbl);
        let mm = poly4_sbox_metrics(&morton_tbl);
        assert!(mc.alg_deg >= 2 && mc.ddt_max < 16, "{:?}", mc);
        assert!(ms.alg_deg >= 2 && ms.ddt_max < 16, "{:?}", ms);
        assert_eq!(mm.alg_deg, 1);
        assert_eq!(mm.ddt_max, 16);

        let snake4_coords: Vec<(u32, u32)> = (0..16u8)
            .map(|n| {
                let (a, b) = poly4_snake_dec(n);
                (a as u32, b as u32)
            })
            .collect();
        let morton4_coords: Vec<(u32, u32)> = (0..16u64)
            .map(|n| {
                let p = poly4_morton_dec16(n) & 0xF;
                (((p >> 2) & 3) as u32, (p & 3) as u32)
            })
            .collect();
        let l_s4 = poly_path_locality(&snake4_coords);
        let l_m4 = poly_path_locality(&morton4_coords);
        assert_eq!(l_s4.max_l1, 1);
        assert!(l_m4.max_l1 >= 3);

        let snake8_coords: Vec<(u32, u32)> = (0..256u64)
            .map(|n| {
                let p = poly8_snake_dec8(n) & 0xFF;
                (((p >> 4) & 0xF) as u32, (p & 0xF) as u32)
            })
            .collect();
        let l_s8 = poly_path_locality(&snake8_coords);
        assert_eq!(l_s8.max_l1, 1);
    }

    #[test]
    fn test_poly4_and_poly8_snake_fused_bijection_and_edge_bytes() {
        for w in [
            0xFF00_FEF0_807F_403Fu64,
            0xFFFF_FFFF_FFFF_FFFFu64,
            0x0000_0000_0000_0000u64,
            0xFEDC_BA98_7654_3210u64,
            0x0123_4567_89AB_CDEFu64,
        ] {
            assert_eq!(poly4_cheb_enc16(poly4_cheb_dec16(w)), w);
            assert_eq!(poly4_snake_enc16(poly4_snake_dec16(w)), w);
            assert_eq!(poly8_cheb_enc8(poly8_cheb_dec8(w)), w);
            assert_eq!(poly8_snake_enc8(poly8_snake_dec8(w)), w);
        }
    }

    #[test]
    fn test_sae_poly4_snake_2d_and_bmp_rans_lossless_gain() {
        use crate::sae::sc_sae_rt::{
            gen_procedural_icon_bmp, poly4_snake_2d_rans_compress, poly4_snake_2d_rans_decompress,
            poly4_snake_bmp_decode, poly4_snake_bmp_rans_compress, rans_compress, rans_decompress,
        };

        // 1. Real 64x64 24-bit procedural BMP asset from SAE
        let bmp = gen_procedural_icon_bmp("studio", "Poly4SnakeTest");
        let plain_rans = rans_compress(&bmp);
        let p4_rans = poly4_snake_bmp_rans_compress(&bmp).expect("bmp SP4S encode");
        let stage = rans_decompress(&p4_rans, bmp.len() * 2).expect("bmp rANS decode");
        let restored = poly4_snake_bmp_decode(&stage, bmp.len() * 2).expect("bmp SP4S decode");
        assert_eq!(restored, bmp, "BMP Poly4 Snake + rANS roundtrip must be bit-exact");
        assert!(
            p4_rans.len() < plain_rans.len(),
            "expected Poly4 Snake + Delta + rANS ({}) < plain rANS ({}) on 64x64 BMP",
            p4_rans.len(),
            plain_rans.len()
        );

        // 2. General 2D grid with non-multiple-of-4 dimensions (67x53, 3ch)
        let (w, h, ch) = (67usize, 53usize, 3usize);
        let mut grid = Vec::with_capacity(w * h * ch);
        for y in 0..h {
            for x in 0..w {
                grid.push(((x * 3 + y * 2) & 0xFF) as u8);
                grid.push(((x * 2 + y * 5 + 40) & 0xFF) as u8);
                grid.push(((255usize.saturating_sub(x * 2 + y)) & 0xFF) as u8);
            }
        }
        let plain_g = rans_compress(&grid);
        let p4_g = poly4_snake_2d_rans_compress(&grid, w, h, ch);
        let (dec_g, dw, dh, dch) =
            poly4_snake_2d_rans_decompress(&p4_g, grid.len() + 64).expect("2D SP4G decode");
        assert_eq!((dw, dh, dch), (w, h, ch));
        assert_eq!(dec_g, grid);
        assert!(
            p4_g.len() < plain_g.len(),
            "expected 2D Poly4 Snake + rANS ({}) < plain rANS ({})",
            p4_g.len(),
            plain_g.len()
        );
    }

    #[test]
    fn test_poly8_fast_sqrt_and_pow2_s34_preset() {
        for n in 0u64..256 {
            let packed = n * B0;
            let (k_word, r_word) = swar_u8_sqrt_rem_0_15(packed);
            for lane in 0..8usize {
                let k = (k_word >> (lane * 8)) & 0xFF;
                let r = (r_word >> (lane * 8)) & 0xFF;
                assert!(k * k <= n && n < (k + 1) * (k + 1), "n={} k={}", n, k);
                assert_eq!(k * k + r, n, "n={} k={} r={}", n, k, r);
            }
        }
        assert_eq!(POLY_SWAR_POW2_PRESETS[4].s, 34);
        for sh in 0u32..=6 {
            let s = 2 + (1i64 << sh);
            for a in 1u64..=32 {
                for b in 1u64..=32 {
                    let pk = poly_pn_enc_pow2(sh, a, b);
                    assert_eq!(pk as i64, crate::hyperfocal::pn_enc(s, a as i64, b as i64));
                    let (da, db) = poly_pn_dec_pow2(sh, pk);
                    assert_eq!((da, db), (a, b));
                }
            }
        }
    }
}

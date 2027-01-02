//! Phase 5 Fast-RNG Probabilistic Memory, LSH, Sketching, JL Projection & A-Res Reservoir Leaf.
//!
//! Pure Rust `std`-only, zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.
//! Acyclic leaf inside `stackc-lm` (`fan_out = 0` inside `stackc-lm`; depends only on root `stackc`).
//!
//! Provides:
//! - `BalTritLshIndex`: multi-probe Charikar random-hyperplane LSH (`6` tables × `10` bits = `1024`
//!   buckets/table) seeded from a canonical `DeepEntropyStream` seed over `BalTrit64` signatures.
//! - `FastBloomFilter`: L1/L2-cache-resident split/double-hashing Bloom filter (`Vec<u64>`).
//! - `CountMinSketch4x256`: 4 KiB L1-resident frequency sketch (never underestimates).
//! - `HyperLogLog64`: 64-byte register cardinality estimator with linear-counting correction.
//! - `SparseJlProjector` & `init_rademacher_jl_matrix`: Achlioptas sparse / Rademacher JL projections.
//! - `weighted_ares_evict_idx`: Algorithm A-Res weighted reservoir eviction in log-space.

use stackc::altbt_swar::BalTrit64;
use stackc::deep_entropy_stream::DeepEntropyStream;

/// Number of independent random-hyperplane LSH band tables.
pub const LSH_TABLES: usize = 8;
/// Bits per LSH table (`2^8 = 256` buckets per table).
pub const LSH_BITS: usize = 8;
const LSH_BUCKETS: usize = 1 << LSH_BITS;
const LSH_LINEAR_THRESHOLD: usize = 128;

/// Canonical versioned seed for `BalTritLshIndex` hyperplanes (V1).
const LSH_SEED_V1: [u8; 32] = [
    0x44, 0x43, 0x4C, 0x53, 0x48, 0x56, 0x30, 0x31,
    0xA5, 0x3C, 0x7E, 0x91, 0x2B, 0x6F, 0x84, 0xD2,
    0x19, 0x5A, 0xC3, 0x0E, 0xF7, 0x48, 0x9D, 0x61,
    0xB0, 0x27, 0x8A, 0x53, 0xDC, 0x16, 0x72, 0xE9,
];

/// Canonical versioned seed for `SparseJlProjector` (2560 -> 64).
const SJL_SEED_V1: [u8; 32] = [
    0x44, 0x43, 0x53, 0x4A, 0x4C, 0x56, 0x30, 0x31,
    0x6B, 0x92, 0x1D, 0xF4, 0x37, 0xA8, 0x50, 0xC9,
    0xE1, 0x24, 0x7F, 0x83, 0x0A, 0xD6, 0x4E, 0xB5,
    0x9C, 0x33, 0x58, 0x11, 0xFE, 0x74, 0x2D, 0x80,
];

#[inline]
fn splitmix64_hash(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn generate_lsh_planes() -> [[BalTrit64; LSH_BITS]; LSH_TABLES] {
    let mut stream = DeepEntropyStream::from_seed_bytes(LSH_SEED_V1, "dc_baltrit_lsh_v1", false);
    let mut tables = [[BalTrit64::ZERO; LSH_BITS]; LSH_TABLES];
    for table in &mut tables {
        for plane in table.iter_mut() {
            let mut trits = [0i8; 64];
            for slot in &mut trits {
                let r = stream.next_usize(3);
                *slot = match r {
                    0 => -1,
                    1 => 0,
                    _ => 1,
                };
            }
            *plane = BalTrit64::from_signs_i8(&trits);
        }
    }
    tables
}

/// Multi-probe Charikar random-hyperplane LSH index over `BalTrit64` signatures.
pub struct BalTritLshIndex {
    planes: [[BalTrit64; LSH_BITS]; LSH_TABLES],
    buckets: Vec<Vec<u32>>,
    len: usize,
}

impl BalTritLshIndex {
    /// Builds an empty LSH index (`len = 0`).
    pub fn empty() -> Self {
        Self {
            planes: generate_lsh_planes(),
            buckets: Vec::new(),
            len: 0,
        }
    }

    /// Builds a multi-probe LSH index from contiguous `BalTrit64` signatures.
    pub fn build(sigs: &[BalTrit64]) -> Self {
        let planes = generate_lsh_planes();
        let len = sigs.len();
        if len <= LSH_LINEAR_THRESHOLD {
            return Self {
                planes,
                buckets: Vec::new(),
                len,
            };
        }
        let mut buckets: Vec<Vec<u32>> = (0..(LSH_TABLES * LSH_BUCKETS))
            .map(|_| Vec::new())
            .collect();
        for (idx, &sig) in sigs.iter().enumerate() {
            if sig.active_count() == 0 {
                continue;
            }
            let id_u32 = idx as u32;
            for (t, t_planes) in planes.iter().enumerate() {
                let mut h = 0usize;
                for (b, &p) in t_planes.iter().enumerate() {
                    if sig.dot_i32(p) >= 0 {
                        h |= 1usize << b;
                    }
                }
                buckets[t * LSH_BUCKETS + h].push(id_u32);
            }
        }
        Self {
            planes,
            buckets,
            len,
        }
    }

    /// Returns candidate indices for `q`.
    /// Bypasses LSH when `len <= 128` to preserve exact full scan with zero overhead.
    pub fn query_candidates(
        &self,
        q: BalTrit64,
        min_candidates: usize,
        max_candidates: usize,
    ) -> Vec<usize> {
        if self.len == 0 || max_candidates == 0 {
            return Vec::new();
        }
        if self.len <= LSH_LINEAR_THRESHOLD || self.buckets.is_empty() {
            return (0..self.len).collect();
        }

        let words = self.len.div_ceil(64);
        let mut seen = vec![0u64; words];
        let mut out = Vec::with_capacity(max_candidates.min(self.len));
        let mut table_hashes = [0usize; LSH_TABLES];
        let mut table_margins = [[0i32; LSH_BITS]; LSH_TABLES];

        // Exact bucket probes across all tables.
        for (t, t_planes) in self.planes.iter().enumerate() {
            let mut h = 0usize;
            for (b, &p) in t_planes.iter().enumerate() {
                let d = q.dot_i32(p);
                table_margins[t][b] = d.abs();
                if d >= 0 {
                    h |= 1usize << b;
                }
            }
            table_hashes[t] = h;
            let bucket = &self.buckets[t * LSH_BUCKETS + h];
            for &id in bucket {
                let idx = id as usize;
                let w = idx >> 6;
                let mask = 1u64 << (idx & 63);
                if (seen[w] & mask) == 0 {
                    seen[w] |= mask;
                    out.push(idx);
                    if out.len() >= max_candidates {
                        return out;
                    }
                }
            }
        }

        let mut probes_used = 0usize;
        // Multi-probe 1-bit flips ordered by smallest hyperplane margin |dot|.
        if out.len() < min_candidates {
            let mut probes: Vec<(i32, usize, usize)> = Vec::with_capacity(LSH_TABLES * LSH_BITS);
            for (t, margins) in table_margins.iter().enumerate() {
                for (b, &m) in margins.iter().enumerate() {
                    probes.push((m, t, b));
                }
            }
            probes.sort_unstable_by_key(|p| p.0);
            for (_, t, b) in probes {
                let flipped = table_hashes[t] ^ (1usize << b);
                let bucket = &self.buckets[t * LSH_BUCKETS + flipped];
                for &id in bucket {
                    let idx = id as usize;
                    let w = idx >> 6;
                    let mask = 1u64 << (idx & 63);
                    if (seen[w] & mask) == 0 {
                        seen[w] |= mask;
                        out.push(idx);
                        if out.len() >= max_candidates {
                            return out;
                        }
                    }
                }
                probes_used += 1;
                if out.len() >= min_candidates && probes_used >= LSH_TABLES {
                    break;
                }
            }
        }
        out
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Cache-resident split/double-hashing Bloom filter (`k = 5` hash probes).
#[derive(Clone, Debug)]
pub struct FastBloomFilter {
    words: Vec<u64>,
    bit_count: usize,
}

impl FastBloomFilter {
    /// Allocates a Bloom filter sized to `kib` KiB (clamped to `[1, 1024]` KiB).
    pub fn new_kib(kib: usize) -> Self {
        let clamped_kib = kib.clamp(1, 1024);
        let n_words = (clamped_kib * 1024) / 8;
        Self {
            words: vec![0u64; n_words],
            bit_count: n_words * 64,
        }
    }

    #[inline]
    pub fn insert_u64(&mut self, key: u64) {
        let h1 = splitmix64_hash(key);
        let h2 = splitmix64_hash(key ^ 0xD1B5_4A32_D192_ED03).rotate_left(17) | 1;
        let m = self.bit_count as u64;
        for i in 0..5u64 {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize;
            self.words[bit >> 6] |= 1u64 << (bit & 63);
        }
    }

    #[inline]
    pub fn contains_u64(&self, key: u64) -> bool {
        let h1 = splitmix64_hash(key);
        let h2 = splitmix64_hash(key ^ 0xD1B5_4A32_D192_ED03).rotate_left(17) | 1;
        let m = self.bit_count as u64;
        for i in 0..5u64 {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) % m) as usize;
            if (self.words[bit >> 6] & (1u64 << (bit & 63))) == 0 {
                return false;
            }
        }
        true
    }

    pub fn clear(&mut self) {
        self.words.fill(0);
    }
}

/// 4 KiB L1-resident Count-Min Sketch (`4 × 256` `u32` counters).
#[derive(Clone, Debug)]
pub struct CountMinSketch4x256 {
    rows: [[u32; 256]; 4],
}

impl Default for CountMinSketch4x256 {
    fn default() -> Self {
        Self::new()
    }
}

impl CountMinSketch4x256 {
    pub const fn new() -> Self {
        Self {
            rows: [[0u32; 256]; 4],
        }
    }

    #[inline]
    pub fn increment(&mut self, key: u64) {
        const SALTS: [u64; 4] = [
            0x243F_6A88_85A3_08D3,
            0x1319_8A2E_0370_7344,
            0xA409_3822_299F_31D0,
            0x082E_FA98_EC4E_6C89,
        ];
        for (r, &salt) in SALTS.iter().enumerate() {
            let col = (splitmix64_hash(key ^ salt) & 0xFF) as usize;
            self.rows[r][col] = self.rows[r][col].saturating_add(1);
        }
    }

    #[inline]
    pub fn estimate(&self, key: u64) -> u32 {
        const SALTS: [u64; 4] = [
            0x243F_6A88_85A3_08D3,
            0x1319_8A2E_0370_7344,
            0xA409_3822_299F_31D0,
            0x082E_FA98_EC4E_6C89,
        ];
        let mut min_c = u32::MAX;
        for (r, &salt) in SALTS.iter().enumerate() {
            let col = (splitmix64_hash(key ^ salt) & 0xFF) as usize;
            let v = self.rows[r][col];
            if v < min_c {
                min_c = v;
            }
        }
        min_c
    }
}

/// 64-byte HyperLogLog cardinality estimator (`m = 64`, `p = 6`).
#[derive(Clone, Debug)]
pub struct HyperLogLog64 {
    regs: [u8; 64],
}

impl Default for HyperLogLog64 {
    fn default() -> Self {
        Self::new()
    }
}

impl HyperLogLog64 {
    pub const fn new() -> Self {
        Self { regs: [0u8; 64] }
    }

    #[inline]
    pub fn add(&mut self, key: u64) {
        let h = splitmix64_hash(key ^ 0x4528_21E6_38D0_1377);
        let idx = (h >> 58) as usize;
        let rem = h << 6;
        let rho = if rem == 0 {
            59u8
        } else {
            (rem.leading_zeros() as u8).saturating_add(1)
        };
        if rho > self.regs[idx] {
            self.regs[idx] = rho;
        }
    }

    pub fn estimate_cardinality(&self) -> f64 {
        const M: f64 = 64.0;
        const ALPHA_64: f64 = 0.709;
        let mut sum_inv = 0.0_f64;
        let mut zeros = 0usize;
        for &r in &self.regs {
            if r == 0 {
                zeros += 1;
            }
            sum_inv += 2.0_f64.powi(-(r as i32));
        }
        let raw = ALPHA_64 * M * M / sum_inv.max(1e-12);
        if raw <= 2.5 * M && zeros > 0 {
            M * (M / (zeros as f64)).ln()
        } else {
            raw
        }
    }
}

/// Achlioptas sparse Rademacher Johnson-Lindenstrauss projector (`2560 -> 64`).
/// Entries are `+1` (1/6), `-1` (1/6), or `0` (2/3), scaled by `sqrt(3 / 64)`.
pub struct SparseJlProjector {
    pos_idx: Vec<Vec<u16>>,
    neg_idx: Vec<Vec<u16>>,
    scale: f32,
}

impl SparseJlProjector {
    /// Builds the canonical deterministic `2560 -> 64` sparse Achlioptas JL projector.
    pub fn new_2560_to_64() -> Self {
        let mut stream = DeepEntropyStream::from_seed_bytes(SJL_SEED_V1, "dc_sjl_2560_64", false);
        let out_dim = 64usize;
        let in_dim = 2560usize;
        let mut pos_idx = Vec::with_capacity(out_dim);
        let mut neg_idx = Vec::with_capacity(out_dim);
        for _ in 0..out_dim {
            let mut pos = Vec::with_capacity(in_dim / 6 + 32);
            let mut neg = Vec::with_capacity(in_dim / 6 + 32);
            for c in 0..in_dim {
                match stream.next_usize(6) {
                    0 => pos.push(c as u16),
                    1 => neg.push(c as u16),
                    _ => {}
                }
            }
            pos_idx.push(pos);
            neg_idx.push(neg);
        }
        let scale = (3.0_f32 / (out_dim as f32)).sqrt();
        Self {
            pos_idx,
            neg_idx,
            scale,
        }
    }

    /// Projects a vector up to length `2560` into `64-D` with bounded JL distortion.
    pub fn project_2560_to_64(&self, h2560: &[f32]) -> [f32; 64] {
        let n = h2560.len();
        let mut out = [0.0_f32; 64];
        for (r, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            for &c in &self.pos_idx[r] {
                let ci = c as usize;
                if ci < n {
                    let v = h2560[ci];
                    if v.is_finite() {
                        acc += v;
                    }
                }
            }
            for &c in &self.neg_idx[r] {
                let ci = c as usize;
                if ci < n {
                    let v = h2560[ci];
                    if v.is_finite() {
                        acc -= v;
                    }
                }
            }
            *slot = acc * self.scale;
        }
        out
    }
}

/// Initializes a dense Rademacher JL matrix (`rows × cols`) scaled by `scale / sqrt(cols)`.
pub fn init_rademacher_jl_matrix(rows: usize, cols: usize, scale: f32, domain: &str) -> Vec<f32> {
    let total = rows.saturating_mul(cols);
    if total == 0 {
        return Vec::new();
    }
    let mut seed = [0u8; 32];
    for (i, byte) in seed.iter_mut().enumerate() {
        let h = splitmix64_hash(0x4A4C_5241_4445_3031 ^ (i as u64).wrapping_mul(0x9E37_79B9));
        let db = domain.as_bytes().get(i % domain.len().max(1)).copied().unwrap_or(0x5A);
        *byte = (h as u8) ^ db;
    }
    let mut stream = DeepEntropyStream::from_seed_bytes(seed, domain, false);
    let eff_scale = scale / (cols.max(1) as f32).sqrt();
    let mut out = Vec::with_capacity(total);
    for _ in 0..total {
        out.push((stream.next_rademacher_f64() as f32) * eff_scale);
    }
    out
}

/// Algorithm A-Res weighted reservoir eviction in log-space (`key = ln(u) / weight`).
/// Skips anchored items (`is_anchor == true`) unless every item is anchored.
/// Returns the index of the victim with the minimum A-Res key.
pub fn weighted_ares_evict_idx(
    items: &[(f64, bool)],
    stream: &mut DeepEntropyStream,
) -> Option<usize> {
    if items.is_empty() {
        return None;
    }
    let has_non_anchor = items.iter().any(|&(_, anc)| !anc);
    let mut victim_idx: Option<usize> = None;
    let mut victim_key = f64::INFINITY;
    for (i, &(raw_w, is_anchor)) in items.iter().enumerate() {
        if has_non_anchor && is_anchor {
            continue;
        }
        let w = if raw_w.is_finite() {
            raw_w.max(1e-6)
        } else {
            1e-6
        };
        let u = stream.next_f64_open().clamp(1e-15, 1.0 - 1e-15);
        let key = u.ln() / w;
        if key < victim_key {
            victim_key = key;
            victim_idx = Some(i);
        }
    }
    victim_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_trit_sig(stream: &mut DeepEntropyStream) -> BalTrit64 {
        let mut t = [0i8; 64];
        for slot in &mut t {
            *slot = match stream.next_usize(3) {
                0 => -1,
                1 => 0,
                _ => 1,
            };
        }
        BalTrit64::from_signs_i8(&t)
    }

    #[test]
    fn lsh_recall_and_culling_on_clustered_vectors() {
        let mut stream = DeepEntropyStream::from_seed_bytes([0x11; 32], "lsh_test", false);
        let n_clusters = 32usize;
        let per_cluster = 32usize; // 1024 total
        let mut centers = Vec::with_capacity(n_clusters);
        for _ in 0..n_clusters {
            centers.push(rand_trit_sig(&mut stream));
        }
        let mut sigs = Vec::with_capacity(n_clusters * per_cluster);
        for &c in &centers {
            for _ in 0..per_cluster {
                let mut trits = [0i8; 64];
                for (i, slot) in trits.iter_mut().enumerate() {
                    let base = c.get(i);
                    // Keep 88% of coordinates identical to cluster center for realistic neighbors.
                    *slot = if stream.next_f64_unit() < 0.88 {
                        base
                    } else {
                        match stream.next_usize(3) {
                            0 => -1,
                            1 => 0,
                            _ => 1,
                        }
                    };
                }
                sigs.push(BalTrit64::from_signs_i8(&trits));
            }
        }
        let index = BalTritLshIndex::build(&sigs);
        let mut recall_hits = 0usize;
        let mut total_cands = 0usize;
        let queries = 20usize;
        for q_i in 0..queries {
            let q = sigs[q_i * per_cluster];
            let mut exact: Vec<(usize, f32)> = sigs
                .iter()
                .enumerate()
                .map(|(i, s)| (i, q.cosine_f32(*s)))
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top10: Vec<usize> = exact.iter().take(10).map(|x| x.0).collect();

            let cands = index.query_candidates(q, 96, 256);
            total_cands += cands.len();
            for t in top10 {
                if cands.contains(&t) {
                    recall_hits += 1;
                }
            }
        }
        let recall = (recall_hits as f64) / ((queries * 10) as f64);
        let avg_cands = (total_cands as f64) / (queries as f64);
        let cull_ratio = 1.0 - (avg_cands / (sigs.len() as f64));
        assert!(recall >= 0.90, "expected recall@10 >= 0.90, got {:.3}", recall);
        assert!(cull_ratio > 0.50, "expected cull ratio > 0.50, got {:.3}", cull_ratio);
    }

    #[test]
    fn bloom_filter_zero_fn_and_low_fp() {
        let mut bf = FastBloomFilter::new_kib(16); // 131,072 bits
        for i in 0..4_000u64 {
            bf.insert_u64(i * 17 + 3);
        }
        for i in 0..4_000u64 {
            assert!(bf.contains_u64(i * 17 + 3));
        }
        let mut fp = 0usize;
        let probes = 4_000u64;
        for i in 0..probes {
            if bf.contains_u64(10_000_000 + i * 31) {
                fp += 1;
            }
        }
        let fp_rate = (fp as f64) / (probes as f64);
        assert!(fp_rate < 0.02, "expected FP < 2%, got {:.4}", fp_rate);
        bf.clear();
        assert!(!bf.contains_u64(3));
    }

    #[test]
    fn count_min_never_underestimates_and_hll_tracks_cardinality() {
        let mut cms = CountMinSketch4x256::new();
        let mut hll = HyperLogLog64::new();
        for k in 1..=200u64 {
            let reps = if k == 7 { 25 } else { 1 };
            for _ in 0..reps {
                cms.increment(k);
                hll.add(k);
            }
        }
        assert!(cms.estimate(7) >= 25);
        for k in 1..=200u64 {
            assert!(cms.estimate(k) >= 1);
        }
        let est = hll.estimate_cardinality();
        let rel_err = (est - 200.0).abs() / 200.0;
        assert!(rel_err < 0.25, "expected HLL error < 25%, got est={:.1} err={:.3}", est, rel_err);
    }

    #[test]
    fn sparse_jl_preserves_inner_products_statistically() {
        let proj = SparseJlProjector::new_2560_to_64();
        let mut stream = DeepEntropyStream::from_seed_bytes([0x42; 32], "jl_test", false);
        let mut a = vec![0.0_f32; 2560];
        let mut b = vec![0.0_f32; 2560];
        for i in 0..2560 {
            let va = stream.next_normal_f64() as f32;
            let vb = 0.7 * va + 0.714 * (stream.next_normal_f64() as f32);
            a[i] = va;
            b[i] = vb;
        }
        let pa = proj.project_2560_to_64(&a);
        let pb = proj.project_2560_to_64(&b);
        let orig_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let orig_na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let orig_nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        let orig_cos = orig_dot / (orig_na * orig_nb);

        let proj_dot: f32 = pa.iter().zip(&pb).map(|(x, y)| x * y).sum();
        let proj_na = pa.iter().map(|x| x * x).sum::<f32>().sqrt();
        let proj_nb = pb.iter().map(|x| x * x).sum::<f32>().sqrt();
        let proj_cos = proj_dot / (proj_na * proj_nb);

        assert!((proj_cos - orig_cos).abs() < 0.25, "orig_cos={:.3} proj_cos={:.3}", orig_cos, proj_cos);
        let mat = init_rademacher_jl_matrix(8, 16, 1.0, "jl_mat");
        assert_eq!(mat.len(), 128);
        assert!(mat.iter().all(|v| v.is_finite() && v.abs() > 0.0));
    }

    #[test]
    fn weighted_ares_evicts_low_weight_and_protects_anchors() {
        let mut stream = DeepEntropyStream::from_seed_bytes([0x77; 32], "ares_test", false);
        let mut low_evicted = 0usize;
        let trials = 200usize;
        let items = [(0.2_f64, false), (5.0_f64, false), (10.0_f64, true)];
        for _ in 0..trials {
            let idx = weighted_ares_evict_idx(&items, &mut stream).unwrap();
            assert_ne!(idx, 2, "anchor must never be evicted when non-anchors exist");
            if idx == 0 {
                low_evicted += 1;
            }
        }
        assert!(low_evicted > 150, "expected low-weight evicted >150/200, got {}", low_evicted);
        let only_anchors = [(1.0_f64, true), (2.0_f64, true)];
        assert!(weighted_ares_evict_idx(&only_anchors, &mut stream).is_some());
        assert_eq!(weighted_ares_evict_idx(&[], &mut stream), None);
    }
}

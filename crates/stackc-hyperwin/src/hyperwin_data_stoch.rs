//! HyperWin Governor Phase 3 Leaf: `BalTrit64` LSH Local Search Accelerator,
//! `O(1)` Stratified Random-Offset Entropy & Hoeffding Early-Stop Classifier,
//! Bloom Duplicate Pre-Screener + Head/Mid/Tail Fingerprint, TPDF Blue-Noise Dither Tile,
//! and Stratified 2D Latin-Hypercube Macroblock Sampler.
//!
//! Pure Rust `std`-only, zero external crates, zero `.unwrap()` / `.expect()` outside `#[cfg(test)]`.
//! Acyclic leaf inside `stackc-hyperwin` (`fan_out = 0` inside `stackc-hyperwin`).

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::ptz_parallel_rans::EntropyClass;
use stackc_lm::deep_mem_lsh::{BalTritLshIndex, FastBloomFilter};

// ============================================================================
// 1. Cloneable Multi-Probe BalTrit64 LSH Accelerator for Desktop Search
// ============================================================================

#[derive(Clone)]
pub struct LocalLshAccelerator {
    inner: Arc<BalTritLshIndex>,
}

impl fmt::Debug for LocalLshAccelerator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalLshAccelerator")
            .field("len", &self.inner.len())
            .finish()
    }
}

impl Default for LocalLshAccelerator {
    fn default() -> Self {
        Self {
            inner: Arc::new(BalTritLshIndex::empty()),
        }
    }
}

impl LocalLshAccelerator {
    pub fn build(sigs: &[BalTrit64]) -> Self {
        Self {
            inner: Arc::new(BalTritLshIndex::build(sigs)),
        }
    }

    pub fn query_candidates(
        &self,
        q: BalTrit64,
        min_cands: usize,
        max_cands: usize,
    ) -> Vec<usize> {
        self.inner.query_candidates(q, min_cands, max_cands)
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

// ============================================================================
// 2. O(1) Stratified Random-Offset File Entropy + Hoeffding Early Stopping
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct StratifiedEntropyScan {
    pub class: EntropyClass,
    pub entropy_bits: f32,
    pub est_savings_pct: f32,
    pub blocks_read: usize,
    pub early_stopped: bool,
}

fn shannon_entropy_bits(buf: &[u8]) -> f64 {
    if buf.is_empty() {
        return 0.0;
    }
    let mut freq = [0u32; 256];
    for &b in buf {
        freq[b as usize] += 1;
    }
    let n = buf.len() as f64;
    let mut h = 0.0_f64;
    for c in freq {
        if c > 0 {
            let p = (c as f64) / n;
            h -= p * p.log2();
        }
    }
    h
}

/// Samples up to `12` LHL-stratified 4 KiB blocks across `[0, file_len]` with Hoeffding early stopping.
pub fn stratified_file_entropy_scan(
    path: &Path,
    file_len: u64,
    stream: &mut DeepEntropyStream,
) -> Option<StratifiedEntropyScan> {
    if file_len == 0 {
        return None;
    }
    let mut f = File::open(path).ok()?;
    let block_sz = 4096u64;
    let max_strata = 12usize.min((file_len.div_ceil(block_sz)) as usize).max(1);
    let mut buf = [0u8; 4096];
    let mut sum_h = 0.0_f64;
    let mut blocks_read = 0usize;
    let mut early_stopped = false;
    let span = file_len.saturating_sub(block_sz);

    for s in 0..max_strata {
        let off = if span == 0 || max_strata == 1 {
            0
        } else {
            let lo = (span * (s as u64)) / (max_strata as u64);
            let hi = (span * ((s + 1) as u64)) / (max_strata as u64);
            if hi > lo {
                lo + (stream.next_u64() % (hi - lo))
            } else {
                lo
            }
        };
        if f.seek(SeekFrom::Start(off)).is_err() {
            continue;
        }
        let Ok(n) = f.read(&mut buf) else { continue };
        if n == 0 {
            continue;
        }
        sum_h += shannon_entropy_bits(&buf[..n]);
        blocks_read += 1;
        if blocks_read >= 4 && blocks_read < max_strata {
            let nf = blocks_read as f64;
            let mean = sum_h / nf;
            let rad = 8.0 * ((2.0 / 0.05_f64).ln() / (2.0 * nf)).sqrt();
            if mean - rad > 7.50 || mean + rad < 6.30 {
                early_stopped = true;
                break;
            }
        }
    }
    if blocks_read == 0 {
        return None;
    }
    let mean_h = (sum_h / (blocks_read as f64)).clamp(0.0, 8.0);
    let (class, est_savings_pct) = if mean_h >= 7.50 {
        (EntropyClass::SkipAlreadyCompressed, 0.0)
    } else if mean_h < 6.30 {
        let sav = ((8.0 - mean_h) / 8.0 * 78.0).clamp(12.0, 75.0) as f32;
        (EntropyClass::CompressibleLzx, sav)
    } else {
        let sav = ((8.0 - mean_h) / 8.0 * 55.0).clamp(5.0, 38.0) as f32;
        (EntropyClass::HotAssetXpress8k, sav)
    };
    Some(StratifiedEntropyScan {
        class,
        entropy_bits: mean_h as f32,
        est_savings_pct,
        blocks_read,
        early_stopped,
    })
}

// ============================================================================
// 3. Bloom Duplicate Size Pre-Screener + Head/Mid/Tail Content Fingerprint
// ============================================================================

/// Only allocates a candidate `Vec<PathBuf>` when a file size collides a second time.
pub struct BloomDupPreScreener {
    bloom: FastBloomFilter,
    first_seen: HashMap<u64, PathBuf>,
    groups: HashMap<u64, Vec<PathBuf>>,
}

impl Default for BloomDupPreScreener {
    fn default() -> Self {
        Self::new()
    }
}

impl BloomDupPreScreener {
    pub fn new() -> Self {
        Self {
            bloom: FastBloomFilter::new_kib(16),
            first_seen: HashMap::new(),
            groups: HashMap::new(),
        }
    }

    pub fn push(&mut self, size: u64, path: PathBuf) {
        if !self.bloom.contains_u64(size) {
            self.bloom.insert_u64(size);
            self.first_seen.insert(size, path);
            return;
        }
        if let Some(grp) = self.groups.get_mut(&size) {
            grp.push(path);
        } else if let Some(prev) = self.first_seen.remove(&size) {
            self.groups.insert(size, vec![prev, path]);
        } else {
            // Bloom false positive: treat as first seen.
            self.first_seen.insert(size, path);
        }
    }

    pub fn into_collision_groups(self) -> HashMap<u64, Vec<PathBuf>> {
        self.groups
    }
}

/// Computes FNV-1a fingerprint over head 4 KiB + mid 4 KiB + tail 4 KiB blocks.
pub fn stratified_content_fingerprint(path: &Path, size: u64) -> Option<u64> {
    let mut f = File::open(path).ok()?;
    let mut buf = [0u8; 4096];
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ size;
    let mut feed = |slice: &[u8]| {
        for &b in slice {
            h ^= b as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    };
    let n1 = f.read(&mut buf).ok()?;
    feed(&buf[..n1]);
    if size > 16_384 {
        let mid = (size / 2).saturating_sub(2048);
        let _ = f.seek(SeekFrom::Start(mid));
        if let Ok(nm) = f.read(&mut buf) {
            feed(&buf[..nm]);
        }
    }
    if size > 4096 {
        let _ = f.seek(SeekFrom::Start(size - 4096));
        if let Ok(n2) = f.read(&mut buf) {
            feed(&buf[..n2]);
        }
    }
    Some(h)
}

// ============================================================================
// 4. L1-Resident TPDF Blue-Noise Dither Tile & LHS Macroblock Sampler
// ============================================================================

/// 16 KiB L1-resident `64 × 64` zero-mean Triangular-PDF blue-noise dither tile.
#[derive(Clone, Debug)]
pub struct TpdfDitherTile64 {
    tile: Vec<f32>,
}

impl TpdfDitherTile64 {
    pub fn generate(stream: &mut DeepEntropyStream) -> Self {
        let n = 64usize;
        let mut raw = vec![0.0_f32; n * n];
        for slot in &mut raw {
            let u1 = stream.next_f64_unit() as f32;
            let u2 = stream.next_f64_unit() as f32;
            *slot = u1 - u2; // TPDF in [-1, 1]
        }
        // 1-pass high-pass 3x3 shaping to push noise energy toward blue frequencies.
        let mut shaped = vec![0.0_f32; n * n];
        let mut sum = 0.0_f64;
        for y in 0..n {
            for x in 0..n {
                let mut nbr = 0.0_f32;
                for dy in [-1isize, 0, 1] {
                    for dx in [-1isize, 0, 1] {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let yy = ((y as isize + dy).rem_euclid(n as isize)) as usize;
                        let xx = ((x as isize + dx).rem_euclid(n as isize)) as usize;
                        nbr += raw[yy * n + xx];
                    }
                }
                let v = (raw[y * n + x] - nbr * 0.125).clamp(-1.0, 1.0);
                shaped[y * n + x] = v;
                sum += v as f64;
            }
        }
        let mean = (sum / ((n * n) as f64)) as f32;
        for slot in &mut shaped {
            *slot = (*slot - mean).clamp(-1.0, 1.0);
        }
        Self { tile: shaped }
    }

    /// Quantizes a 10-bit P010 value (`0..=1023`) to 8-bit (`0..=255`) with temporal golden-ratio TPDF dither.
    #[inline]
    pub fn quantize_p010_to_u8_tpdf(&self, val_10b: u16, x: usize, y: usize, frame_idx: u64) -> u8 {
        let tx = (x.wrapping_add((frame_idx.wrapping_mul(17)) as usize)) & 63;
        let ty = (y.wrapping_add((frame_idx.wrapping_mul(31)) as usize)) & 63;
        let d = self.tile[ty * 64 + tx];
        let v = (val_10b.min(1023) as f32) * (255.0 / 1023.0) + d * 0.5;
        v.round().clamp(0.0, 255.0) as u8
    }

    pub fn mean(&self) -> f32 {
        let s: f64 = self.tile.iter().map(|&v| v as f64).sum();
        (s / (self.tile.len() as f64)) as f32
    }
}

/// Samples up to `k` macroblock coordinates `(tx, ty)` using 2D stratified Latin-Hypercube sampling.
pub fn sample_macroblock_lhs(
    tw: usize,
    th: usize,
    k: usize,
    stream: &mut DeepEntropyStream,
) -> Vec<(usize, usize)> {
    if tw == 0 || th == 0 || k == 0 {
        return Vec::new();
    }
    let count = k.min(tw.saturating_mul(th));
    let mut perm_y: Vec<usize> = (0..count).collect();
    for i in (1..count).rev() {
        let j = stream.next_usize(i + 1);
        perm_y.swap(i, j);
    }
    let mut out = Vec::with_capacity(count);
    for (i, &py) in perm_y.iter().enumerate() {
        let fx = ((i as f64) + stream.next_f64_unit()) / (count as f64);
        let fy = ((py as f64) + stream.next_f64_unit()) / (count as f64);
        let tx = ((fx * (tw as f64)) as usize).min(tw - 1);
        let ty = ((fy * (th as f64)) as usize).min(th - 1);
        out.push((tx, ty));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn local_lsh_accelerator_clones_and_queries() {
        let acc = LocalLshAccelerator::default();
        assert!(acc.is_empty());
        let sigs = vec![BalTrit64::ZERO; 4];
        let b = LocalLshAccelerator::build(&sigs);
        let c = b.clone();
        assert_eq!(c.len(), 4);
        assert_eq!(c.query_candidates(BalTrit64::ZERO, 4, 4).len(), 4);
    }

    #[test]
    fn stratified_entropy_distinguishes_ascii_vs_random() {
        let dir = std::env::temp_dir().join(format!("hw_ent_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ascii_p = dir.join("ascii.txt");
        let rand_p = dir.join("rand.bin");
        fs::write(&ascii_p, "AAAAABBBBBCCCCCDDDDDEEEEE\n".repeat(4000)).unwrap();
        let mut rng = DeepEntropyStream::from_seed_bytes([0x99; 32], "ent_rand", false);
        let mut rbytes = vec![0u8; 100_000];
        rng.fill_bytes(&mut rbytes);
        fs::write(&rand_p, &rbytes).unwrap();

        let ea = stratified_file_entropy_scan(&ascii_p, 100_000, &mut rng).unwrap();
        let er = stratified_file_entropy_scan(&rand_p, 100_000, &mut rng).unwrap();
        assert_eq!(ea.class, EntropyClass::CompressibleLzx);
        assert_eq!(er.class, EntropyClass::SkipAlreadyCompressed);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bloom_dup_screener_and_mid_file_fingerprint() {
        let dir = std::env::temp_dir().join(format!("hw_dup_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut b1 = vec![0x11u8; 40_000];
        let mut b2 = b1.clone();
        b2[20_000] = 0x99; // differs only in the middle!
        let p1 = dir.join("a.bin");
        let p2 = dir.join("b.bin");
        let p3 = dir.join("c.bin");
        fs::write(&p1, &b1).unwrap();
        fs::write(&p2, &b2).unwrap();
        fs::write(&p3, b"unique_small").unwrap();

        let mut screener = BloomDupPreScreener::new();
        screener.push(40_000, p1.clone());
        screener.push(40_000, p2.clone());
        screener.push(12, p3);
        let cols = screener.into_collision_groups();
        assert_eq!(cols.len(), 1);
        let f1 = stratified_content_fingerprint(&p1, 40_000).unwrap();
        let f2 = stratified_content_fingerprint(&p2, 40_000).unwrap();
        assert_ne!(f1, f2, "head+mid+tail fingerprint must catch middle differences");
        b1[0] = 0x11;
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tpdf_tile_zero_mean_and_lhs_macroblock_bounds() {
        let mut stream = DeepEntropyStream::from_seed_bytes([0xC1; 32], "dither_t", false);
        let tile = TpdfDitherTile64::generate(&mut stream);
        assert!(tile.mean().abs() < 1e-4);
        let q0 = tile.quantize_p010_to_u8_tpdf(0, 0, 0, 0);
        let q1 = tile.quantize_p010_to_u8_tpdf(1023, 3, 5, 1);
        assert!(q0 <= 1);
        assert!(q1 >= 254);

        let samples = sample_macroblock_lhs(64, 36, 32, &mut stream);
        assert_eq!(samples.len(), 32);
        assert!(samples.iter().all(|&(x, y)| x < 64 && y < 36));
    }
}

//! ArkBoost v2.12.1 — FastCDC Parallel `PTZ-LZ2` Dedup Save Archiver, Hardware SHA-NI SHA-256,
//! Entropy-Guided Storage Scanner (Parallel WOF), Parallel 64-Slot LRU Restore & BC7/BC6H Suite.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, zero DLL injection.
//! `fan_out = 6`: `crate::ark_boost_core`, `crate::deep_entropy_stream`, `crate::deep_io`,
//! `crate::ecstatica_core`, `crate::ptz_parallel_rans`, `crate::ue5_boost_stoch`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufReader, BufWriter, Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::ark_boost_core::{inspect_ue5_utoc_file, ArkBoostPlan, ArkHostAudit, ARK_BOOST_VERSION};
use crate::deep_io::write_atomic_bytes;
use crate::ecstatica_core::ParallelPool;
use crate::ptz_parallel_rans::{
    decode_parallel_rans_32way, decompress_bc7_blocks, encode_parallel_rans_32way, ptz_lz2_decode,
    ptz_lz2_encode, scan_bytes_entropy_class, scan_file_entropy_class, supercompress_bc7_blocks,
    EntropyClass,
};

pub const ARKZ_MAGIC: [u8; 4] = *b"ARKZ";
pub const ARKZ_VERSION: u32 = 1;
pub const ARKZ_VERSION_V2: u32 = 2;
const ARKZ2_CHUNK_BYTES: usize = 256 * 1024;
const CDC_MIN: usize = 32 * 1024;
const CDC_NORMAL: usize = 128 * 1024;
const CDC_MAX: usize = ARKZ2_CHUNK_BYTES;
const CDC_MASK_S: u64 = 0xFFFF_C000_0000_0000;
const CDC_MASK_L: u64 = 0xFFFF_0000_0000_0000;
const ARKZ2_LRU_CAP: usize = 64;
const MAX_ARKZ_FILES: usize = 65_536;
const MAX_ARKZ_UNIQUE_CHUNKS: usize = 4_194_304;
const MAX_ARKZ_RESTORE_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB zip-bomb guard

type EntropyScanItem = (usize, Option<(EntropyClass, f32)>);

static DATA_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn shared_data_pool() -> &'static ParallelPool {
    static POOL: std::sync::OnceLock<ParallelPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| ParallelPool::new(None))
}

fn unique_tmp_path(base: &Path) -> PathBuf {
    let seq = DATA_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut os = base.as_os_str().to_os_string();
    os.push(format!(".tmp.{}.{seq}", std::process::id()));
    PathBuf::from(os)
}

struct TempFileGuard(Option<PathBuf>);
impl TempFileGuard {
    fn new(p: PathBuf) -> Self {
        Self(Some(p))
    }
    fn path(&self) -> &Path {
        self.0.as_deref().unwrap_or_else(|| Path::new(""))
    }
    fn disarm(&mut self) {
        self.0 = None;
    }
}
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = fs::remove_file(p);
        }
    }
}

const fn make_gear_table() -> [u64; 256] {
    let mut t = [0u64; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut x = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        t[i] = x ^ (x >> 31);
        i += 1;
    }
    t
}

const GEAR_LUT: [u64; 256] = make_gear_table();

/// FastCDC Gear rolling-hash boundary detector (`min=32 KiB`, `normal=128 KiB`, `max=256 KiB`).
/// Automatically re-syncs chunk boundaries after insertions/deletions.
#[inline]
fn find_fastcdc_cut(data: &[u8]) -> usize {
    let max_end = data.len().min(CDC_MAX);
    if max_end <= CDC_MIN {
        return max_end;
    }
    let normal_end = max_end.min(CDC_NORMAL);
    let mut fp = 0u64;
    let warm_start = CDC_MIN.saturating_sub(64);
    for &b in &data[warm_start..CDC_MIN] {
        fp = (fp << 1).wrapping_add(GEAR_LUT[b as usize]);
    }
    let mut i = CDC_MIN;
    while i < normal_end {
        fp = (fp << 1).wrapping_add(GEAR_LUT[data[i] as usize]);
        if (fp & CDC_MASK_S) == 0 {
            return i + 1;
        }
        i += 1;
    }
    while i < max_end {
        fp = (fp << 1).wrapping_add(GEAR_LUT[data[i] as usize]);
        if (fp & CDC_MASK_L) == 0 {
            return i + 1;
        }
        i += 1;
    }
    max_end
}

// ============================================================================
// 1. Compact Pure-Rust FIPS 180-4 SHA-256 (Zero Extra Crate Imports)
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

#[inline]
fn sha256_compress(h: &mut [u32; 8], chunk: &[u8; 64]) {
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
    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
        (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sha", enable = "sse4.1", enable = "ssse3")]
unsafe fn sha256_compress_shani(h: &mut [u32; 8], chunk: &[u8; 64]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let shuf_mask = _mm_set_epi64x(
        0x0c0d_0e0f_0809_0a0b_u64 as i64,
        0x0405_0607_0001_0203_u64 as i64,
    );
    let tmp0 = _mm_loadu_si128(h.as_ptr().cast());
    let mut state1 = _mm_loadu_si128(h.as_ptr().add(4).cast());
    let tmp0 = _mm_shuffle_epi32(tmp0, 0xB1);
    state1 = _mm_shuffle_epi32(state1, 0x1B);
    let mut state0 = _mm_alignr_epi8(tmp0, state1, 8);
    state1 = _mm_blend_epi16(state1, tmp0, 0xF0);
    let abef_save = state0;
    let cdgh_save = state1;

    let kp = SHA256_K.as_ptr();
    let cp = chunk.as_ptr();

    // Rounds 0..3
    let mut msg0 = _mm_shuffle_epi8(_mm_loadu_si128(cp.cast()), shuf_mask);
    let mut msg = _mm_add_epi32(msg0, _mm_loadu_si128(kp.cast()));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

    // Rounds 4..7
    let mut msg1 = _mm_shuffle_epi8(_mm_loadu_si128(cp.add(16).cast()), shuf_mask);
    msg = _mm_add_epi32(msg1, _mm_loadu_si128(kp.add(4).cast()));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg0 = _mm_sha256msg1_epu32(msg0, msg1);

    // Rounds 8..11
    let mut msg2 = _mm_shuffle_epi8(_mm_loadu_si128(cp.add(32).cast()), shuf_mask);
    msg = _mm_add_epi32(msg2, _mm_loadu_si128(kp.add(8).cast()));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg1 = _mm_sha256msg1_epu32(msg1, msg2);

    // Rounds 12..15
    let mut msg3 = _mm_shuffle_epi8(_mm_loadu_si128(cp.add(48).cast()), shuf_mask);
    msg = _mm_add_epi32(msg3, _mm_loadu_si128(kp.add(12).cast()));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    let mut tmp = _mm_alignr_epi8(msg3, msg2, 4);
    msg0 = _mm_add_epi32(msg0, tmp);
    msg0 = _mm_sha256msg2_epu32(msg0, msg3);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg2 = _mm_sha256msg1_epu32(msg2, msg3);

    // Rounds 16..63 in 16-round unrolled schedule
    let mut r = 16usize;
    while r < 64 {
        msg = _mm_add_epi32(msg0, _mm_loadu_si128(kp.add(r).cast()));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg0, msg3, 4);
        msg1 = _mm_add_epi32(msg1, tmp);
        msg1 = _mm_sha256msg2_epu32(msg1, msg0);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg3 = _mm_sha256msg1_epu32(msg3, msg0);

        msg = _mm_add_epi32(msg1, _mm_loadu_si128(kp.add(r + 4).cast()));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg1, msg0, 4);
        msg2 = _mm_add_epi32(msg2, tmp);
        msg2 = _mm_sha256msg2_epu32(msg2, msg1);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        msg = _mm_add_epi32(msg2, _mm_loadu_si128(kp.add(r + 8).cast()));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        tmp = _mm_alignr_epi8(msg2, msg1, 4);
        msg3 = _mm_add_epi32(msg3, tmp);
        msg3 = _mm_sha256msg2_epu32(msg3, msg2);
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        msg = _mm_add_epi32(msg3, _mm_loadu_si128(kp.add(r + 12).cast()));
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
        if r + 16 < 64 {
            tmp = _mm_alignr_epi8(msg3, msg2, 4);
            msg0 = _mm_add_epi32(msg0, tmp);
            msg0 = _mm_sha256msg2_epu32(msg0, msg3);
        }
        msg = _mm_shuffle_epi32(msg, 0x0E);
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
        if r + 16 < 64 {
            msg2 = _mm_sha256msg1_epu32(msg2, msg3);
        }
        r += 16;
    }

    state0 = _mm_add_epi32(state0, abef_save);
    state1 = _mm_add_epi32(state1, cdgh_save);
    let t_out = _mm_shuffle_epi32(state0, 0x1B);
    let s1_out = _mm_shuffle_epi32(state1, 0xB1);
    let out_hi = _mm_blend_epi16(t_out, s1_out, 0xF0);
    let out_lo = _mm_alignr_epi8(s1_out, t_out, 8);
    _mm_storeu_si128(h.as_mut_ptr().cast(), out_hi);
    _mm_storeu_si128(h.as_mut_ptr().add(4).cast(), out_lo);
}

fn has_sha_ni() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        static HAS_SHANI: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS_SHANI.get_or_init(|| {
            std::arch::is_x86_feature_detected!("sha")
                && std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("ssse3")
        })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Pure-Rust scalar FIPS 180-4 SHA-256 reference (used on non-SHA-NI CPUs & parity tests).
pub fn ark_sha256_scalar(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];
    let (blocks, rem) = data.as_chunks::<64>();
    for blk in blocks {
        sha256_compress(&mut h, blk);
    }
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_len = if rem.len() + 9 <= 64 { 64 } else { 128 };
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
    let (tail_blocks, _) = tail[..tail_len].as_chunks::<64>();
    for blk in tail_blocks {
        sha256_compress(&mut h, blk);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Zero-allocation FIPS 180-4 SHA-256 with runtime Intel/AMD SHA-NI hardware acceleration.
pub fn ark_sha256(data: &[u8]) -> [u8; 32] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_sha_ni() {
        let mut h: [u32; 8] = [
            0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
            0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
        ];
        let (blocks, rem) = data.as_chunks::<64>();
        // SAFETY: `has_sha_ni()` verified `sha`, `sse4.1`, and `ssse3` CPU features at runtime.
        unsafe {
            for blk in blocks {
                sha256_compress_shani(&mut h, blk);
            }
        }
        let mut tail = [0u8; 128];
        tail[..rem.len()].copy_from_slice(rem);
        tail[rem.len()] = 0x80;
        let tail_len = if rem.len() + 9 <= 64 { 64 } else { 128 };
        let bit_len = (data.len() as u64).wrapping_mul(8);
        tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
        let (tail_blocks, _) = tail[..tail_len].as_chunks::<64>();
        // SAFETY: `has_sha_ni()` verified `sha`, `sse4.1`, and `ssse3` CPU features at runtime.
        unsafe {
            for blk in tail_blocks {
                sha256_compress_shani(&mut h, blk);
            }
        }
        let mut out = [0u8; 32];
        for (i, word) in h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        return out;
    }
    ark_sha256_scalar(data)
}

pub fn ark_sha256_hex(data: &[u8]) -> String {
    let digest = ark_sha256(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

// ============================================================================
// 2. Entropy-Guided Storage Scanner (`BalTrit64` + 12 KB Shannon) & WOF Script
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct ArkStorageEntropyReport {
    pub root: PathBuf,
    pub files_scanned: usize,
    pub total_mb: f64,
    pub lzx_files: usize,
    pub lzx_mb: f64,
    pub xpress_files: usize,
    pub xpress_mb: f64,
    pub skipped_files: usize,
    pub skipped_mb: f64,
    pub est_savings_mb: f64,
    pub lzx_paths: Vec<PathBuf>,
    pub xpress_paths: Vec<PathBuf>,
    pub summary: String,
}

fn walk_entropy_files(dir: &Path, depth: usize, max_files: usize, out: &mut Vec<(PathBuf, u64)>) {
    if depth > 5 || out.len() >= max_files {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        if out.len() >= max_files {
            break;
        }
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let p = entry.path();
        if ft.is_dir() {
            walk_entropy_files(&p, depth + 1, max_files, out);
        } else if ft.is_file() {
            let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
            if sz >= 4_096 {
                out.push((p, sz));
            }
        }
    }
}

pub fn scan_ark_storage_entropy(root: &Path, max_files: usize) -> ArkStorageEntropyReport {
    let mut rep = ArkStorageEntropyReport {
        root: root.to_path_buf(),
        ..ArkStorageEntropyReport::default()
    };
    if max_files == 0 {
        return rep;
    }
    if let Ok(meta) = fs::symlink_metadata(root) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return rep;
        }
    } else {
        return rep;
    }
    let mut files: Vec<(PathBuf, u64)> = Vec::new();
    let cap = max_files.clamp(1, 20_000);
    walk_entropy_files(root, 0, cap, &mut files);
    let n = files.len();
    let results: std::sync::Mutex<Vec<EntropyScanItem>> =
        std::sync::Mutex::new(Vec::with_capacity(n));
    if n > 0 {
        let pool = shared_data_pool();
        pool.par_for(n, 4, |start, end| {
            let mut stream = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("ark_entropy_scan");
            let mut local = Vec::with_capacity(end - start);
            for (idx, (p, sz)) in files[start..end].iter().enumerate() {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let path_lc = p.to_string_lossy().replace('/', "\\").to_ascii_lowercase();
                let is_blocked_wof = path_lc.contains("\\battleye\\")
                    || path_lc.ends_with("\\battleye")
                    || matches!(
                        ext.as_str(),
                        "exe" | "dll" | "sys" | "ark" | "arkprofile" | "arktribe" | "bak" | "sav"
                            | "mp4" | "mkv" | "bik" | "bk2" | "webm" | "zst" | "ptz" | "7z"
                            | "zip" | "rar" | "pak" | "utoc" | "upipelinecache" | "ushaderprecache"
                    );
                let is_ucas = ext == "ucas";
                let is_oodle_ucas = is_ucas
                    && inspect_ue5_utoc_file(&p.with_extension("utoc"))
                        .map(|h| h.is_compressed)
                        .unwrap_or(false);
                let s = if is_blocked_wof || is_oodle_ucas {
                    None
                } else if is_ucas || *sz >= 256 * 1024 {
                    // LHL-stratified 12-block probe + Hoeffding early stopping (no nested par_for).
                    crate::ue5_boost_stoch::stratified_ue5_file_entropy_scan(p, &mut stream)
                        .map(|x| (x.class, x.est_savings_pct))
                } else {
                    scan_file_entropy_class(p).map(|x| (x.class, x.est_savings_pct))
                };
                local.push((start + idx, s));
            }
            if let Ok(mut g) = results.lock() {
                g.extend(local);
            }
        });
    }
    let mut ordered: Vec<Option<(EntropyClass, f32)>> = vec![None; n];
    if let Ok(items) = results.into_inner() {
        for (idx, v) in items {
            if idx < n {
                ordered[idx] = v;
            }
        }
    }
    for ((p, sz), scan) in files.into_iter().zip(ordered) {
        let mb = sz as f64 / (1024.0 * 1024.0);
        rep.files_scanned += 1;
        rep.total_mb += mb;
        match scan {
            Some((EntropyClass::CompressibleLzx, pct)) => {
                rep.lzx_files += 1;
                rep.lzx_mb += mb;
                rep.est_savings_mb += mb * (pct as f64 / 100.0);
                if rep.lzx_paths.len() < 4_096 {
                    rep.lzx_paths.push(p);
                }
            }
            Some((EntropyClass::HotAssetXpress8k, pct)) => {
                rep.xpress_files += 1;
                rep.xpress_mb += mb;
                rep.est_savings_mb += mb * (pct as f64 / 100.0) * 0.72;
                if rep.xpress_paths.len() < 4_096 {
                    rep.xpress_paths.push(p);
                }
            }
            _ => {
                rep.skipped_files += 1;
                rep.skipped_mb += mb;
            }
        }
    }
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Entropy-Guided Storage (WOF) Scan ===");
    let _ = writeln!(s, "Root       : {}", rep.root.display());
    let _ = writeln!(s, "Scanned    : {} files ({:.2} MB)", rep.files_scanned, rep.total_mb);
    let _ = writeln!(s, "LZX (Cold) : {} files ({:.2} MB) — H <= 5.45 bits/byte", rep.lzx_files, rep.lzx_mb);
    let _ = writeln!(s, "XPRESS8K   : {} files ({:.2} MB) — hot assets, multi-GB/s decode", rep.xpress_files, rep.xpress_mb);
    let _ = writeln!(s, "Skipped    : {} files ({:.2} MB) — already compressed or unreadable (0 wasted TBW)", rep.skipped_files, rep.skipped_mb);
    if rep.lzx_files > rep.lzx_paths.len() || rep.xpress_files > rep.xpress_paths.len() {
        let _ = writeln!(s, "Note       : Script export path list capped at 4096 entries per class");
    }
    let _ = writeln!(s, "Est. Saved : {:.2} MB (100% BattlEye-safe transparent OS NTFS WOF)", rep.est_savings_mb);
    rep.summary = s;
    rep
}

/// Exports a reversible PowerShell helper using native Windows `compact.exe` WOF compression.
/// Run with `-Revert` to uncompress every touched file cleanly (`compact.exe /u /exe`).
pub fn export_ark_wof_compression_script(
    out_dir: &Path,
    rep: &ArkStorageEntropyReport,
) -> Result<String, String> {
    let script_path = out_dir.join("apply_ark_wof_compression.ps1");
    let mut lines: Vec<String> = vec![
        "\u{FEFF}param([switch]$Revert)".to_string(),
        format!("# ArkBoost v{ARK_BOOST_VERSION} - Entropy-Guided Reversible NTFS WOF Compression Script"),
        "# 100% BattlEye-safe: skips running game, System/Encrypted/Offline/ReparsePoint/Compressed/ReadOnly files.".to_string(),
        "$ErrorActionPreference = 'Continue'".to_string(),
        "if (Get-Process ArkAscended -ErrorAction SilentlyContinue) { Write-Error 'Close ARK: Survival Ascended before running WOF compression.'; exit 1 }".to_string(),
    ];
    let ps_quote = |p: &Path| -> String {
        let raw_s = p.display().to_string();
        let raw = raw_s
            .strip_prefix(r"\\?\UNC\")
            .map(|r| format!(r"\\{r}"))
            .or_else(|| raw_s.strip_prefix(r"\\?\").map(|r| r.to_string()))
            .unwrap_or(raw_s);
        let mut out = String::with_capacity(raw.len() + 2);
        out.push('\'');
        for ch in raw.chars() {
            match ch {
                '\r' | '\n' | '\0' => {}
                '\'' => out.push_str("''"),
                '\u{2018}' => out.push_str("\u{2018}\u{2018}"),
                '\u{2019}' => out.push_str("\u{2019}\u{2019}"),
                '\u{201A}' => out.push_str("\u{201A}\u{201A}"),
                '\u{201B}' => out.push_str("\u{201B}\u{201B}"),
                _ => out.push(ch),
            }
        }
        out.push('\'');
        out
    };
    if rep.lzx_paths.is_empty() && rep.xpress_paths.is_empty() {
        lines.push("Write-Output 'No compressible candidate files detected.'".to_string());
    } else {
        lines.push("$lzx = @(".to_string());
        for p in &rep.lzx_paths {
            lines.push(format!("  {}", ps_quote(p)));
        }
        lines.push(")".to_string());
        lines.push("$xp8 = @(".to_string());
        for p in &rep.xpress_paths {
            lines.push(format!("  {}", ps_quote(p)));
        }
        lines.push(")".to_string());
        lines.push("$skipMask = [IO.FileAttributes]::System -bor [IO.FileAttributes]::Encrypted -bor [IO.FileAttributes]::Offline -bor [IO.FileAttributes]::ReparsePoint -bor [IO.FileAttributes]::ReadOnly".to_string());
        lines.push("function Test-IsNtfs([string]$Path) { try { $root = [IO.Path]::GetPathRoot($Path); if (-not $root) { return $false }; $drv = [IO.DriveInfo]::new($root); return ($drv.DriveFormat -eq 'NTFS') } catch { return $false } }".to_string());
        lines.push("if ($Revert) {".to_string());
        lines.push("  $ok = 0; $fail = 0; $skip = 0".to_string());
        lines.push("  $revSkip = [IO.FileAttributes]::System -bor [IO.FileAttributes]::Encrypted -bor [IO.FileAttributes]::Offline -bor [IO.FileAttributes]::ReparsePoint".to_string());
        lines.push("  foreach ($f in ($lzx + $xp8)) { if ((Test-Path -LiteralPath $f -PathType Leaf) -and (Test-IsNtfs $f)) { $it = Get-Item -LiteralPath $f -Force -ErrorAction SilentlyContinue; if ($it -and (($it.Attributes -band $revSkip) -eq 0)) { $wasRo = ($it.Attributes -band [IO.FileAttributes]::ReadOnly) -ne 0; if ($wasRo) { $it.IsReadOnly = $false }; compact.exe /u /exe $f | Out-Null; if ($LASTEXITCODE -eq 0) { $ok++ } else { $fail++ }; if ($wasRo) { try { $it.IsReadOnly = $true } catch {} } } else { $skip++ } } else { $skip++ } }".to_string());
        lines.push("  Write-Output \"WOF_REVERT_DONE|ok=$ok|fail=$fail|skip=$skip\"".to_string());
        lines.push("  if ($fail -gt 0 -and $ok -eq 0) { Write-Error 'All WOF revert operations failed.'; exit 1 }".to_string());
        lines.push("} else {".to_string());
        lines.push("  $ok = 0; $fail = 0; $skip = 0".to_string());
        lines.push("  $applyMask = $skipMask -bor [IO.FileAttributes]::Compressed".to_string());
        lines.push("  foreach ($f in $lzx) { if ((Test-Path -LiteralPath $f -PathType Leaf) -and (Test-IsNtfs $f)) { $it = Get-Item -LiteralPath $f -Force -ErrorAction SilentlyContinue; if ($it -and (($it.Attributes -band $applyMask) -eq 0)) { compact.exe /c /exe:lzx $f | Out-Null; if ($LASTEXITCODE -eq 0) { $ok++ } else { $fail++ } } else { $skip++ } } else { $skip++ } }".to_string());
        lines.push("  foreach ($f in $xp8) { if ((Test-Path -LiteralPath $f -PathType Leaf) -and (Test-IsNtfs $f)) { $it = Get-Item -LiteralPath $f -Force -ErrorAction SilentlyContinue; if ($it -and (($it.Attributes -band $applyMask) -eq 0)) { compact.exe /c /exe:xpress8k $f | Out-Null; if ($LASTEXITCODE -eq 0) { $ok++ } else { $fail++ } } else { $skip++ } } else { $skip++ } }".to_string());
        lines.push("  Write-Output \"WOF_APPLY_DONE|ok=$ok|fail=$fail|skip=$skip\"".to_string());
        lines.push("  if ($fail -gt 0 -and $ok -eq 0) { Write-Error 'All WOF apply operations failed.'; exit 1 }".to_string());
        lines.push("}".to_string());
    }
    let body = lines.join("\r\n") + "\r\n";
    write_atomic_bytes(&script_path, body.as_bytes())?;
    Ok(script_path.display().to_string())
}

// ============================================================================
// 3. Crash-Proof 32-Way Parallel `PZR1` Save-World Archiver (`ARKZ` v1)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct ArkSaveBackupReport {
    pub archive_path: String,
    pub codec: &'static str,
    pub files_packed: usize,
    pub unique_chunks: usize,
    pub dedup_chunks: usize,
    pub dedup_saved_bytes: u64,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub ratio: f64,
    pub sha256_hex: String,
    pub elapsed_ms: f64,
}

fn is_staging_tmp_name(fname_lc: &str) -> bool {
    if let Some((_, tail)) = fname_lc.rsplit_once(".tmp.") {
        let mut parts = tail.split('.');
        if let (Some(pid_s), Some(seq_s), None) = (parts.next(), parts.next(), parts.next()) {
            return !pid_s.is_empty()
                && !seq_s.is_empty()
                && pid_s.bytes().all(|b| b.is_ascii_digit())
                && seq_s.bytes().all(|b| b.is_ascii_digit());
        }
    }
    false
}

fn check_archive_path_collisions(rels: &[&str], label: &str) -> Result<(), String> {
    let mut seen_files: std::collections::HashSet<String> = std::collections::HashSet::with_capacity(rels.len());
    let mut seen_dirs: std::collections::HashSet<String> = std::collections::HashSet::new();
    for &rel in rels {
        let lc = rel.to_lowercase();
        if !seen_files.insert(lc.clone()) {
            return Err(format!("{label} duplicate case-insensitive path: {rel}"));
        }
        let mut prefix = String::with_capacity(lc.len());
        let segs: Vec<&str> = lc.split('/').collect();
        for seg in &segs[..segs.len().saturating_sub(1)] {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(seg);
            seen_dirs.insert(prefix.clone());
        }
    }
    for f in &seen_files {
        if seen_dirs.contains(f) {
            return Err(format!("{label} file/directory prefix collision: {f}"));
        }
    }
    Ok(())
}

fn collect_save_files(
    base: &Path,
    cur: &Path,
    depth: usize,
    exclude_archive: Option<&Path>,
    out: &mut Vec<(String, PathBuf, u64)>,
) {
    if depth > 6 || out.len() >= MAX_ARKZ_FILES {
        return;
    }
    let Ok(rd) = fs::read_dir(cur) else { return };
    for entry in rd.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_symlink() {
            continue;
        }
        let p = entry.path();
        if ft.is_dir() {
            collect_save_files(base, &p, depth + 1, exclude_archive, out);
        } else if ft.is_file() {
            let fname_lc = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if is_staging_tmp_name(&fname_lc) {
                continue;
            }
            if let Some(ex) = exclude_archive {
                let p_canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                if p_canon == ex
                    || p_canon.to_string_lossy().eq_ignore_ascii_case(&ex.to_string_lossy())
                {
                    continue;
                }
            }
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            if matches!(ext.as_str(), "ark" | "arkprofile" | "arktribe" | "profilebak" | "tribebak" | "ini" | "bak") {
                if let Ok(rel) = p.strip_prefix(base) {
                    let rel_norm = rel.to_string_lossy().replace('\\', "/");
                    if is_safe_archive_rel_path(&rel_norm) {
                        let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                        out.push((rel_norm, p, sz));
                    }
                }
            }
        }
    }
}

fn is_windows_reserved_name(seg: &str) -> bool {
    let stem = seg
        .split('.')
        .next()
        .unwrap_or(seg)
        .trim_end_matches(' ')
        .to_uppercase();
    matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
            | "COM\u{00B9}" | "COM\u{00B2}" | "COM\u{00B3}"
            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
            | "LPT\u{00B9}" | "LPT\u{00B2}" | "LPT\u{00B3}"
    )
}

fn is_safe_archive_rel_path(rel: &str) -> bool {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\\') || rel.contains(':') {
        return false;
    }
    if rel.chars().any(|c| {
        (c as u32) < 0x20 || matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*')
    }) {
        return false;
    }
    !rel.split('/').any(|seg| {
        seg.is_empty()
            || seg == "."
            || seg == ".."
            || seg.ends_with('.')
            || seg.ends_with(' ')
            || is_windows_reserved_name(seg)
    })
}

fn ensure_no_symlink_components(base: &Path, rel: &str) -> Result<PathBuf, String> {
    if rel.len() > 240 {
        return Err(format!("Refusing archive path longer than 240 chars: {rel}"));
    }
    let mut target = base.to_path_buf();
    for seg in rel.split('/') {
        target.push(seg);
        if let Ok(meta) = fs::symlink_metadata(&target) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "Refusing to traverse or overwrite symlink: {}",
                    target.display()
                ));
            }
        }
    }
    Ok(target)
}

#[cfg(windows)]
fn to_win_long_path_wide(p: &Path) -> Vec<u16> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFullPathNameW(
            lp_file_name: *const u16,
            n_buffer_length: u32,
            lp_buffer: *mut u16,
            lp_file_part: *mut *mut u16,
        ) -> u32;
    }
    let raw = p.to_string_lossy().replace('/', "\\");
    let raw_w: Vec<u16> = raw.encode_utf16().chain(std::iter::once(0)).collect();
    let abs = if raw.starts_with(r"\\?\") {
        raw
    } else {
        let mut buf = vec![0u16; 1024];
        // SAFETY: null-terminated UTF-16 input path and valid output buffer.
        let need = unsafe { GetFullPathNameW(raw_w.as_ptr(), buf.len() as u32, buf.as_mut_ptr(), std::ptr::null_mut()) } as usize;
        if need > 0 && need < buf.len() {
            String::from_utf16_lossy(&buf[..need])
        } else if need >= buf.len() && need <= 32_768 {
            buf.resize(need + 2, 0);
            let got = unsafe { GetFullPathNameW(raw_w.as_ptr(), buf.len() as u32, buf.as_mut_ptr(), std::ptr::null_mut()) } as usize;
            if got > 0 && got < buf.len() {
                String::from_utf16_lossy(&buf[..got])
            } else {
                raw
            }
        } else {
            raw
        }
    };
    let abs_u16_len = abs.encode_utf16().count();
    let is_unc = abs.starts_with(r"\\") && !abs.starts_with(r"\\?\");
    let is_drive_abs = {
        let b = abs.as_bytes();
        b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'\\'
    };
    if abs_u16_len >= 248 && !abs.starts_with(r"\\?\") && (is_unc || is_drive_abs) {
        let prefixed = if let Some(rest) = abs.strip_prefix(r"\\") {
            format!(r"\\?\UNC\{rest}")
        } else {
            format!(r"\\?\{abs}")
        };
        prefixed.encode_utf16().chain(std::iter::once(0)).collect()
    } else {
        abs.encode_utf16().chain(std::iter::once(0)).collect()
    }
}

fn remove_file_clear_ro(p: &Path) {
    if let Ok(meta) = fs::symlink_metadata(p) {
        if meta.file_type().is_file() {
            let mut perms = meta.permissions();
            if perms.readonly() {
                #[allow(clippy::permissions_set_readonly_false)]
                perms.set_readonly(false);
                let _ = fs::set_permissions(p, perms);
            }
        }
    }
    let _ = fs::remove_file(p);
}

/// Power-loss-atomic file replace via Win32 `MoveFileExW(REPLACE_EXISTING | WRITE_THROUGH)`.
/// Clears read-only attributes on `dst_path` first so restores over protected files succeed.
fn atomic_commit_file(tmp_path: &Path, dst_path: &Path) -> Result<(), String> {
    if let Some(par) = dst_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(par).map_err(|e| format!("mkdir {}: {e}", par.display()))?;
    }
    let mut cleared_ro = false;
    if let Ok(meta) = fs::symlink_metadata(dst_path) {
        if meta.file_type().is_symlink() {
            let _ = fs::remove_file(tmp_path);
            return Err(format!("Refusing to overwrite symlink: {}", dst_path.display()));
        }
        if meta.file_type().is_file() {
            let mut perms = meta.permissions();
            if perms.readonly() {
                #[allow(clippy::permissions_set_readonly_false)]
                perms.set_readonly(false);
                cleared_ro = fs::set_permissions(dst_path, perms).is_ok();
            }
        }
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn MoveFileExW(src: *const u16, dst: *const u16, flags: u32) -> i32;
        }
        const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
        const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
        let wsrc = to_win_long_path_wide(tmp_path);
        let wdst = to_win_long_path_wide(dst_path);
        for attempt in 0..4 {
            // SAFETY: null-terminated UTF-16 staging & destination paths; atomic replace.
            let ok = unsafe {
                MoveFileExW(
                    wsrc.as_ptr(),
                    wdst.as_ptr(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
                )
            };
            if ok != 0 {
                return Ok(());
            }
            if attempt < 3 {
                std::thread::sleep(std::time::Duration::from_millis(16u64 << attempt));
            }
        }
        if cleared_ro {
            if let Ok(meta) = fs::symlink_metadata(dst_path) {
                let mut perms = meta.permissions();
                perms.set_readonly(true);
                let _ = fs::set_permissions(dst_path, perms);
            }
        }
        let err = std::io::Error::last_os_error();
        let _ = fs::remove_file(tmp_path);
        Err(format!("MoveFileExW {}: {err}", dst_path.display()))
    }
    #[cfg(not(windows))]
    {
        let _ = cleared_ro;
        fs::rename(tmp_path, dst_path).map_err(|e| {
            let _ = fs::remove_file(tmp_path);
            format!("rename {}: {e}", dst_path.display())
        })
    }
}

fn flush_cdc_batch(
    pool: &ParallelPool,
    pending: &mut Vec<(u32, [u8; 32], Vec<u8>)>,
    f_out: &mut BufWriter<fs::File>,
    cur_off: &mut u64,
    chunk_offsets: &mut [u64],
) -> Result<(), String> {
    if pending.is_empty() {
        return Ok(());
    }
    let m = pending.len();
    // `None` = store `raw` directly with codec 0 (zero clone on incompressible/unshrunk chunks).
    let encoded: Vec<std::sync::Mutex<Option<Vec<u8>>>> =
        (0..m).map(|_| std::sync::Mutex::new(None)).collect();
    pool.par_for(m, 1, |start, end| {
        for i in start..end {
            let raw = &pending[i].2;
            let skip = scan_bytes_entropy_class(&raw[..raw.len().min(4_096)]).class
                == EntropyClass::SkipAlreadyCompressed;
            if !skip {
                let comp = ptz_lz2_encode(raw, 2);
                if comp.len() < raw.len() {
                    if let Ok(mut g) = encoded[i].lock() {
                        *g = Some(comp);
                    }
                }
            }
        }
    });
    for ((cid, c_sha, raw), slot) in pending.drain(..).zip(encoded) {
        let comp_opt = slot
            .into_inner()
            .map_err(|_| "encoder lock poisoned".to_string())?;
        let (codec, payload): (u8, &[u8]) = match &comp_opt {
            Some(c) => (1u8, c.as_slice()),
            None => (0u8, raw.as_slice()),
        };
        chunk_offsets[cid as usize] = *cur_off;
        f_out.write_all(&[codec]).map_err(|e| e.to_string())?;
        f_out.write_all(&(raw.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        f_out.write_all(&(payload.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        f_out.write_all(&c_sha).map_err(|e| e.to_string())?;
        f_out.write_all(payload).map_err(|e| e.to_string())?;
        *cur_off += 41 + payload.len() as u64;
    }
    Ok(())
}

/// Streams `.ark`/`.arkprofile`/`.arktribe`/`.ini`/`.bak` files under `src_dir` into a
/// power-loss-atomic **`ARKZ v2`** archive using **FastCDC Gear chunking** (`32-256 KiB`),
/// hardware SHA-NI dedup, entropy skip gate, and multi-core zero-clone batched `PTZ-LZ2`.
pub fn backup_ark_saves_pzr1(src_dir: &Path, out_archive: &Path) -> Result<ArkSaveBackupReport, String> {
    if !src_dir.is_dir() {
        return Err(format!("Save source directory not found: {}", src_dir.display()));
    }
    if let Ok(meta) = fs::symlink_metadata(out_archive) {
        if meta.file_type().is_symlink() || meta.is_dir() {
            return Err(format!(
                "Archive output path cannot be a symlink or directory: {}",
                out_archive.display()
            ));
        }
    }
    if let Some(par) = out_archive.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(par).map_err(|e| format!("mkdir {}: {e}", par.display()))?;
    }
    let t0 = Instant::now();
    let exclude_canon = {
        let par = match out_archive.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let pc = fs::canonicalize(par).ok();
        let fname = out_archive.file_name();
        pc.zip(fname).map(|(d, f)| d.join(f))
    };
    let mut files: Vec<(String, PathBuf, u64)> = Vec::new();
    collect_save_files(src_dir, src_dir, 0, exclude_canon.as_deref(), &mut files);
    if files.is_empty() {
        return Err(format!("No .ark/.arkprofile/.arktribe/.profilebak/.tribebak/.ini/.bak files found in {}", src_dir.display()));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut tmp_guard = TempFileGuard::new(unique_tmp_path(out_archive));
    let mut f_out = BufWriter::new(
        fs::File::create(tmp_guard.path()).map_err(|e| format!("create {}: {e}", tmp_guard.path().display()))?,
    );
    let mut header = [0u8; 16];
    header[..4].copy_from_slice(&ARKZ_MAGIC);
    header[4..8].copy_from_slice(&ARKZ_VERSION_V2.to_le_bytes());
    f_out.write_all(&header).map_err(|e| format!("write header: {e}"))?;

    let rel_refs: Vec<&str> = files.iter().map(|(r, _, _)| r.as_str()).collect();
    check_archive_path_collisions(&rel_refs, "ARKZ v2")?;

    let pool = shared_data_pool();
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let batch_cap = (cores * 2).clamp(16, 64);
    let mut cur_off = 16u64;
    let mut chunk_bloom = crate::ue5_boost_stoch::ChunkBloomFilter::new(20);
    let mut chunk_map: HashMap<[u8; 32], u32> = HashMap::new();
    let mut chunk_offsets: Vec<u64> = Vec::new();
    let mut pending: Vec<(u32, [u8; 32], Vec<u8>)> = Vec::with_capacity(batch_cap);
    let mut dedup_chunks = 0usize;
    let mut dedup_saved_bytes = 0u64;
    let mut total_raw = 0u64;
    let mut file_entries: Vec<(String, u64, Vec<u32>)> = Vec::with_capacity(files.len());
    let mut win = vec![0u8; CDC_MAX * 4];

    for (rel, path, _) in &files {
        let mut fin = BufReader::new(fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?);
        let mut file_len = 0u64;
        let mut chunk_ids: Vec<u32> = Vec::new();
        let mut win_pos = 0usize;
        let mut win_len = 0usize;
        let mut eof = false;

        loop {
            if win_len - win_pos < CDC_MAX && !eof {
                if win_pos > 0 {
                    win.copy_within(win_pos..win_len, 0);
                    win_len -= win_pos;
                    win_pos = 0;
                }
                while !eof && win_len < win.len() && win_len < CDC_MAX * 2 {
                    match fin.read(&mut win[win_len..]) {
                        Ok(0) => eof = true,
                        Ok(n) => win_len += n,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => {
                            return Err(format!("read {}: {e}", path.display()));
                        }
                    }
                }
            }
            if win_pos >= win_len {
                break;
            }
            let cut = find_fastcdc_cut(&win[win_pos..win_len]);
            let slice = &win[win_pos..win_pos + cut];
            file_len += cut as u64;
            total_raw += cut as u64;
            let c_sha = ark_sha256(slice);
            let existing_cid = if chunk_bloom.may_contain(&c_sha) {
                chunk_map.get(&c_sha).copied()
            } else {
                None
            };
            if let Some(cid) = existing_cid {
                chunk_ids.push(cid);
                dedup_chunks += 1;
                dedup_saved_bytes += cut as u64;
            } else {
                if chunk_offsets.len() >= MAX_ARKZ_UNIQUE_CHUNKS {
                    return Err("ARKZ v2 exceeded maximum unique chunk limit".to_string());
                }
                let cid = u32::try_from(chunk_offsets.len())
                    .map_err(|_| "ARKZ v2 chunk ID overflow".to_string())?;
                chunk_offsets.push(0);
                chunk_bloom.insert(&c_sha);
                chunk_map.insert(c_sha, cid);
                pending.push((cid, c_sha, slice.to_vec()));
                chunk_ids.push(cid);
                if pending.len() >= batch_cap {
                    flush_cdc_batch(&pool, &mut pending, &mut f_out, &mut cur_off, &mut chunk_offsets)?;
                }
            }
            win_pos += cut;
        }
        file_entries.push((rel.clone(), file_len, chunk_ids));
    }

    flush_cdc_batch(&pool, &mut pending, &mut f_out, &mut cur_off, &mut chunk_offsets)?;

    // Build & seal manifest
    let file_cnt_u32 = u32::try_from(file_entries.len())
        .map_err(|_| "ARKZ v2 file count overflow".to_string())?;
    let chunk_cnt_u32 = u32::try_from(chunk_offsets.len())
        .map_err(|_| "ARKZ v2 chunk count overflow".to_string())?;
    let mut manifest: Vec<u8> = Vec::with_capacity(8 + chunk_offsets.len() * 8 + file_entries.len() * 64);
    manifest.extend_from_slice(&file_cnt_u32.to_le_bytes());
    manifest.extend_from_slice(&chunk_cnt_u32.to_le_bytes());
    for &off in &chunk_offsets {
        manifest.extend_from_slice(&off.to_le_bytes());
    }
    for (rel, flen, cids) in &file_entries {
        let rel_u32 = u32::try_from(rel.len())
            .map_err(|_| "ARKZ v2 path length overflow".to_string())?;
        let cid_cnt_u32 = u32::try_from(cids.len())
            .map_err(|_| "ARKZ v2 chunk list length overflow".to_string())?;
        manifest.extend_from_slice(&rel_u32.to_le_bytes());
        manifest.extend_from_slice(rel.as_bytes());
        manifest.extend_from_slice(&flen.to_le_bytes());
        manifest.extend_from_slice(&cid_cnt_u32.to_le_bytes());
        for &cid in cids {
            manifest.extend_from_slice(&cid.to_le_bytes());
        }
    }
    if manifest.len() > 64 * 1024 * 1024 {
        return Err("ARKZ v2 manifest exceeds 64 MiB limit".to_string());
    }
    let manifest_len_u32 = u32::try_from(manifest.len())
        .map_err(|_| "ARKZ v2 manifest length overflow".to_string())?;
    let manifest_sha = ark_sha256(&manifest);
    let manifest_offset = cur_off;
    f_out.write_all(&manifest_len_u32.to_le_bytes()).map_err(|e| e.to_string())?;
    f_out.write_all(&manifest_sha).map_err(|e| e.to_string())?;
    f_out.write_all(&manifest).map_err(|e| e.to_string())?;
    let archive_bytes = cur_off + 36 + manifest.len() as u64;

    let mut inner = f_out.into_inner().map_err(|e| format!("flush {}: {e}", tmp_guard.path().display()))?;
    inner.seek(SeekFrom::Start(8)).map_err(|e| e.to_string())?;
    inner.write_all(&manifest_offset.to_le_bytes()).map_err(|e| e.to_string())?;
    inner.sync_all().map_err(|e| format!("sync {}: {e}", tmp_guard.path().display()))?;
    drop(inner);

    atomic_commit_file(tmp_guard.path(), out_archive)?;
    tmp_guard.disarm();

    let mut sha_hex = String::with_capacity(64);
    for b in manifest_sha {
        let _ = write!(sha_hex, "{b:02x}");
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ratio = if archive_bytes == 0 || total_raw == 0 {
        1.0
    } else {
        total_raw as f64 / archive_bytes as f64
    };
    Ok(ArkSaveBackupReport {
        archive_path: out_archive.display().to_string(),
        codec: "ARKZ2-FASTCDC-LZ2+DEDUP",
        files_packed: file_entries.len(),
        unique_chunks: chunk_offsets.len(),
        dedup_chunks,
        dedup_saved_bytes,
        raw_bytes: total_raw,
        compressed_bytes: archive_bytes,
        ratio,
        sha256_hex: sha_hex,
        elapsed_ms,
    })
}

fn decode_and_verify_arkz2_chunk(
    codec: u8,
    raw_len: usize,
    c_sha_exp: &[u8; 32],
    payload: &[u8],
) -> Result<Vec<u8>, String> {
    let decoded = match codec {
        0 => payload.to_vec(),
        1 => ptz_lz2_decode(payload, raw_len)
            .map_err(|e| format!("ARKZ v2 PTZ-LZ2 decode error: {e}"))?,
        _ => {
            return Err(format!("ARKZ v2 unknown chunk codec: {codec}"));
        }
    };
    if decoded.len() != raw_len || ark_sha256(&decoded) != *c_sha_exp {
        return Err(
            "ARKZ v2 chunk SHA-256 integrity check FAILED — data corrupted or tampered".into(),
        );
    }
    Ok(decoded)
}

type Arkz2Miss = (u32, u8, usize, [u8; 32], Vec<u8>);
type Arkz2DecodeSlot = std::sync::Mutex<Option<Result<Vec<u8>, String>>>;

fn restore_arkz_v2(archive_path: &Path, dest_dir: &Path) -> Result<(usize, u64, String), String> {
    let raw_file = fs::File::open(archive_path).map_err(|e| format!("open {}: {e}", archive_path.display()))?;
    let arc_len = raw_file.metadata().map_err(|e| e.to_string())?.len();
    let mut fin = BufReader::with_capacity(256 * 1024, raw_file);
    let mut hdr = [0u8; 16];
    fin.read_exact(&mut hdr).map_err(|e| format!("read header: {e}"))?;
    let manifest_off = u64::from_le_bytes([
        hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
    ]);
    let m_hdr_end = manifest_off
        .checked_add(36)
        .ok_or_else(|| "ARKZ v2 manifest offset overflow".to_string())?;
    if manifest_off < 16 || m_hdr_end > arc_len {
        return Err("ARKZ v2 invalid manifest offset".into());
    }
    fin.seek(SeekFrom::Start(manifest_off)).map_err(|e| e.to_string())?;
    let mut m_hdr = [0u8; 36];
    fin.read_exact(&mut m_hdr).map_err(|e| format!("read manifest header: {e}"))?;
    let m_len = u32::from_le_bytes([m_hdr[0], m_hdr[1], m_hdr[2], m_hdr[3]]) as usize;
    let m_end = m_hdr_end
        .checked_add(m_len as u64)
        .ok_or_else(|| "ARKZ v2 manifest length overflow".to_string())?;
    if m_end > arc_len || m_len > 64 * 1024 * 1024 {
        return Err("ARKZ v2 manifest truncated or oversized".into());
    }
    let mut expected_sha = [0u8; 32];
    expected_sha.copy_from_slice(&m_hdr[4..36]);
    let mut manifest = vec![0u8; m_len];
    fin.read_exact(&mut manifest).map_err(|e| format!("read manifest: {e}"))?;
    let mut fin_pos = m_end;
    let actual_sha = ark_sha256(&manifest);
    if actual_sha != expected_sha {
        return Err("ARKZ v2 manifest SHA-256 integrity check FAILED — archive corrupted or tampered".into());
    }

    if manifest.len() < 8 {
        return Err("ARKZ v2 manifest body too short".into());
    }
    let file_count = u32::from_le_bytes([manifest[0], manifest[1], manifest[2], manifest[3]]) as usize;
    let unique_count = u32::from_le_bytes([manifest[4], manifest[5], manifest[6], manifest[7]]) as usize;
    let mut pos = 8usize;
    let rem_chunks = manifest.len().saturating_sub(pos);
    let chunk_tbl_bytes = unique_count
        .checked_mul(8)
        .ok_or_else(|| "ARKZ v2 chunk offset table overflow".to_string())?;
    if unique_count > MAX_ARKZ_UNIQUE_CHUNKS || chunk_tbl_bytes > rem_chunks {
        return Err("ARKZ v2 truncated or oversized chunk offset table".into());
    }
    let mut chunk_offsets = Vec::with_capacity(unique_count);
    for _ in 0..unique_count {
        let off = u64::from_le_bytes([
            manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3],
            manifest[pos + 4], manifest[pos + 5], manifest[pos + 6], manifest[pos + 7],
        ]);
        let off_min_end = off
            .checked_add(41)
            .ok_or_else(|| "ARKZ v2 chunk offset overflow".to_string())?;
        if off < 16 || off_min_end > manifest_off {
            return Err("ARKZ v2 invalid chunk offset".into());
        }
        chunk_offsets.push(off);
        pos += 8;
    }

    // Parse & validate ALL paths & chunk indices before writing anything to disk.
    let rem_files = manifest.len().saturating_sub(pos);
    let min_files_bytes = file_count
        .checked_mul(16)
        .ok_or_else(|| "ARKZ v2 file count overflow".to_string())?;
    if file_count > MAX_ARKZ_FILES || min_files_bytes > rem_files {
        return Err("ARKZ v2 truncated or oversized file table".into());
    }
    let mut files: Vec<(String, u64, Vec<u32>)> = Vec::with_capacity(file_count);
    let mut planned_total_bytes = 0u64;
    for _ in 0..file_count {
        let rlen_end = pos
            .checked_add(4)
            .ok_or_else(|| "ARKZ v2 rel_len overflow".to_string())?;
        if rlen_end > manifest.len() {
            return Err("ARKZ v2 truncated rel_len".into());
        }
        let rlen = u32::from_le_bytes([manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3]]) as usize;
        pos = rlen_end;
        let entry_meta_end = pos
            .checked_add(rlen)
            .and_then(|v| v.checked_add(12))
            .ok_or_else(|| "ARKZ v2 file entry overflow".to_string())?;
        if entry_meta_end > manifest.len() {
            return Err("ARKZ v2 truncated file entry".into());
        }
        let rel = std::str::from_utf8(&manifest[pos..pos + rlen])
            .map_err(|_| "ARKZ v2 invalid UTF-8 path".to_string())?
            .to_string();
        if !is_safe_archive_rel_path(&rel) {
            return Err(format!("ARKZ v2 rejected unsafe path: {rel}"));
        }
        pos += rlen;
        let flen = u64::from_le_bytes([
            manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3],
            manifest[pos + 4], manifest[pos + 5], manifest[pos + 6], manifest[pos + 7],
        ]);
        planned_total_bytes = planned_total_bytes
            .checked_add(flen)
            .ok_or_else(|| "ARKZ v2 total restore size overflow".to_string())?;
        if planned_total_bytes > MAX_ARKZ_RESTORE_BYTES {
            return Err(format!("ARKZ v2 restore exceeds {MAX_ARKZ_RESTORE_BYTES} byte safety cap"));
        }
        pos += 8;
        let n_chunks = u32::from_le_bytes([manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3]]) as usize;
        pos += 4;
        let cid_bytes = n_chunks
            .checked_mul(4)
            .ok_or_else(|| "ARKZ v2 chunk list overflow".to_string())?;
        if cid_bytes > manifest.len().saturating_sub(pos) {
            return Err("ARKZ v2 truncated chunk id list".into());
        }
        let mut cids = Vec::with_capacity(n_chunks);
        for _ in 0..n_chunks {
            let cid = u32::from_le_bytes([manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3]]);
            if (cid as usize) >= unique_count {
                return Err("ARKZ v2 chunk index out of range".into());
            }
            cids.push(cid);
            pos += 4;
        }
        files.push((rel, flen, cids));
    }
    if pos != manifest.len() {
        return Err("ARKZ v2 manifest has unexpected trailing bytes".into());
    }

    let rel_refs: Vec<&str> = files.iter().map(|(r, _, _)| r.as_str()).collect();
    check_archive_path_collisions(&rel_refs, "ARKZ v2")?;

    let pool = shared_data_pool();
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let batch_cap = (cores * 2).clamp(16, 64);
    let mut total_bytes = 0u64;
    let mut lru: Vec<(u32, Vec<u8>)> = Vec::with_capacity(ARKZ2_LRU_CAP);
    // Stage all restored temp files first; commit atomically only after every file/chunk passes SHA-256.
    let mut staged: Vec<(TempFileGuard, PathBuf)> = Vec::with_capacity(files.len());
    for (rel, expected_flen, cids) in files {
        let target = ensure_no_symlink_components(dest_dir, &rel)?;
        if let Some(par) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(par).map_err(|e| format!("mkdir {}: {e}", par.display()))?;
        }
        let tmp_guard = TempFileGuard::new(unique_tmp_path(&target));
        let mut fout = BufWriter::new(
            fs::File::create(tmp_guard.path()).map_err(|e| format!("create {}: {e}", tmp_guard.path().display()))?,
        );
        let mut wrote = 0u64;
        for win in cids.chunks(batch_cap) {
            let mut seen_miss: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut misses: Vec<Arkz2Miss> = Vec::new();
            for &cid in win {
                if lru.iter().any(|(id, _)| *id == cid) || !seen_miss.insert(cid) {
                    continue;
                }
                let off = chunk_offsets[cid as usize];
                if off != fin_pos {
                    fin.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
                }
                let mut ch = [0u8; 41];
                fin.read_exact(&mut ch).map_err(|e| format!("read chunk hdr: {e}"))?;
                let codec = ch[0];
                let raw_len = u32::from_le_bytes([ch[1], ch[2], ch[3], ch[4]]) as usize;
                let comp_len = u32::from_le_bytes([ch[5], ch[6], ch[7], ch[8]]) as usize;
                let mut c_sha_exp = [0u8; 32];
                c_sha_exp.copy_from_slice(&ch[9..41]);
                let chunk_end = off
                    .checked_add(41)
                    .and_then(|v| v.checked_add(comp_len as u64))
                    .ok_or_else(|| "ARKZ v2 chunk bounds overflow".to_string())?;
                if chunk_end > manifest_off
                    || raw_len > ARKZ2_CHUNK_BYTES
                    || comp_len > ARKZ2_CHUNK_BYTES * 2
                    || (codec == 0 && comp_len != raw_len)
                    || (codec == 1 && comp_len > raw_len.max(64))
                {
                    return Err("ARKZ v2 chunk bounds corrupted".into());
                }
                let mut payload = vec![0u8; comp_len];
                fin.read_exact(&mut payload).map_err(|e| format!("read chunk payload: {e}"))?;
                fin_pos = chunk_end;
                misses.push((cid, codec, raw_len, c_sha_exp, payload));
            }

            let mut win_decoded: HashMap<u32, Vec<u8>> = HashMap::with_capacity(misses.len());
            if misses.len() == 1 {
                if let Some((cid, codec, raw_len, c_sha_exp, payload)) = misses.pop() {
                    let dec = decode_and_verify_arkz2_chunk(codec, raw_len, &c_sha_exp, &payload)?;
                    win_decoded.insert(cid, dec);
                }
            } else if misses.len() >= 2 {
                let m = misses.len();
                let slots: Vec<Arkz2DecodeSlot> =
                    (0..m).map(|_| std::sync::Mutex::new(None)).collect();
                let raw_items: Vec<Arkz2Miss> = misses;
                pool.par_for(m, 1, |start, end| {
                    for i in start..end {
                        let (_, codec, raw_len, ref c_sha_exp, ref payload) = raw_items[i];
                        let res = decode_and_verify_arkz2_chunk(
                            codec,
                            raw_len,
                            c_sha_exp,
                            payload.as_slice(),
                        );
                        if let Ok(mut g) = slots[i].lock() {
                            *g = Some(res);
                        }
                    }
                });
                for (item, slot) in raw_items.into_iter().zip(slots) {
                    let dec = slot
                        .into_inner()
                        .map_err(|_| "decoder lock poisoned".to_string())?
                        .ok_or_else(|| "ARKZ v2 missing decoded chunk".to_string())??;
                    win_decoded.insert(item.0, dec);
                }
            }

            for &cid in win {
                if let Some(hit_pos) = lru.iter().position(|(id, _)| *id == cid) {
                    let entry = lru.remove(hit_pos);
                    let chunk_len = entry.1.len() as u64;
                    if wrote.saturating_add(chunk_len) > expected_flen
                        || total_bytes.saturating_add(wrote).saturating_add(chunk_len) > MAX_ARKZ_RESTORE_BYTES
                    {
                        return Err("ARKZ v2 restore exceeds expected length or safety cap".into());
                    }
                    fout.write_all(&entry.1).map_err(|e| e.to_string())?;
                    wrote += chunk_len;
                    lru.push(entry);
                } else if let Some(buf) = win_decoded.get(&cid) {
                    let chunk_len = buf.len() as u64;
                    if wrote.saturating_add(chunk_len) > expected_flen
                        || total_bytes.saturating_add(wrote).saturating_add(chunk_len) > MAX_ARKZ_RESTORE_BYTES
                    {
                        return Err("ARKZ v2 restore exceeds expected length or safety cap".into());
                    }
                    fout.write_all(buf).map_err(|e| e.to_string())?;
                    wrote += chunk_len;
                } else {
                    return Err("ARKZ v2 decoded chunk lookup missing".into());
                }
            }
            // Deterministic LRU insertion/eviction in sequential window order.
            for &cid in win {
                if let Some(dec) = win_decoded.remove(&cid) {
                    if lru.len() >= ARKZ2_LRU_CAP {
                        lru.remove(0);
                    }
                    lru.push((cid, dec));
                }
            }
        }
        if wrote != expected_flen {
            return Err("ARKZ v2 restored file length mismatch".into());
        }
        if total_bytes.saturating_add(wrote) > MAX_ARKZ_RESTORE_BYTES {
            return Err("ARKZ v2 restored bytes exceed safety cap".into());
        }
        let inner = fout.into_inner().map_err(|e| e.to_string())?;
        inner.sync_all().map_err(|e| e.to_string())?;
        drop(inner);
        staged.push((tmp_guard, target));
        total_bytes += wrote;
    }
    // Two-phase backup/rollback commit so a mid-restore failure never leaves mixed old/new files.
    let mut backups: Vec<(PathBuf, Option<PathBuf>)> = Vec::with_capacity(staged.len());
    let mut commit_err: Option<String> = None;
    for (mut tmp_guard, target) in staged {
        let bak_opt = if target.is_file() {
            let bak_p = unique_tmp_path(&target);
            match fs::copy(&target, &bak_p) {
                Ok(_) => Some(bak_p),
                Err(e) => {
                    commit_err = Some(format!("backup {}: {e}", target.display()));
                    None
                }
            }
        } else {
            None
        };
        if commit_err.is_some() {
            break;
        }
        if let Err(e) = atomic_commit_file(tmp_guard.path(), &target) {
            if let Some(bak_p) = &bak_opt {
                remove_file_clear_ro(bak_p);
            }
            commit_err = Some(e);
            break;
        }
        tmp_guard.disarm();
        backups.push((target, bak_opt));
    }
    if let Some(err) = commit_err {
        for (target, bak_opt) in backups.into_iter().rev() {
            if let Some(bak_p) = bak_opt {
                let _ = atomic_commit_file(&bak_p, &target);
            } else {
                remove_file_clear_ro(&target);
            }
        }
        return Err(err);
    }
    for (_, bak_opt) in backups {
        if let Some(bak_p) = bak_opt {
            remove_file_clear_ro(&bak_p);
        }
    }

    let mut sha_hex = String::with_capacity(64);
    for b in actual_sha {
        let _ = write!(sha_hex, "{b:02x}");
    }
    Ok((file_count, total_bytes, sha_hex))
}

/// Verifies `ARKZ` header & SHA-256 BEFORE extracting any files, with strict path-traversal protection.
/// Supports both `ARKZ v2` (streaming `PTZ-LZ2` + dedup) and legacy `ARKZ v1` (`PZR1`).
pub fn restore_ark_saves_pzr1(archive_path: &Path, dest_dir: &Path) -> Result<(usize, u64, String), String> {
    if archive_path.is_dir() {
        return Err(format!("Archive path is a directory: {}", archive_path.display()));
    }
    if let Ok(meta) = fs::symlink_metadata(dest_dir) {
        if meta.file_type().is_symlink() || meta.is_file() {
            return Err(format!(
                "Restore destination cannot be a symlink or regular file: {}",
                dest_dir.display()
            ));
        }
    }
    let mut head = [0u8; 8];
    {
        let mut f = fs::File::open(archive_path).map_err(|e| format!("read {}: {e}", archive_path.display()))?;
        f.read_exact(&mut head).map_err(|_| "Invalid ARKZ save archive header".to_string())?;
    }
    if head[..4] != ARKZ_MAGIC {
        return Err("Invalid ARKZ save archive header".into());
    }
    let ver = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    if ver == ARKZ_VERSION_V2 {
        return restore_arkz_v2(archive_path, dest_dir);
    }
    if ver != ARKZ_VERSION {
        return Err(format!("Unsupported ARKZ version: {ver}"));
    }
    let arc_meta = fs::symlink_metadata(archive_path).map_err(|e| format!("stat {}: {e}", archive_path.display()))?;
    if arc_meta.file_type().is_symlink() || !arc_meta.is_file() || arc_meta.len() > 4u64 * 1024 * 1024 * 1024 {
        return Err("ARKZ v1 archive rejected (symlink, non-file, or >4 GiB)".into());
    }
    let archive = fs::read(archive_path).map_err(|e| format!("read {}: {e}", archive_path.display()))?;
    if archive.len() < 44 {
        return Err("Invalid ARKZ v1 save archive header".into());
    }
    let expected_count = u32::from_le_bytes([archive[8], archive[9], archive[10], archive[11]]) as usize;
    let mut expected_sha = [0u8; 32];
    expected_sha.copy_from_slice(&archive[12..44]);

    let pool = shared_data_pool();
    let raw_blob = decode_parallel_rans_32way(&archive[44..], &pool)?;
    let actual_sha = ark_sha256(&raw_blob);
    if actual_sha != expected_sha {
        return Err("ARKZ SHA-256 integrity check FAILED — archive corrupted or tampered".into());
    }

    // Parse & validate ALL paths before writing a single byte to disk.
    if raw_blob.len() < 4 {
        return Err("ARKZ payload truncated".into());
    }
    let count = u32::from_le_bytes([raw_blob[0], raw_blob[1], raw_blob[2], raw_blob[3]]) as usize;
    if count != expected_count {
        return Err("ARKZ file count mismatch".into());
    }
    let mut pos = 4usize;
    let min_entries = count
        .checked_mul(12)
        .ok_or_else(|| "ARKZ file count overflow".to_string())?;
    if count > MAX_ARKZ_FILES || min_entries > raw_blob.len().saturating_sub(pos) {
        return Err("ARKZ truncated or oversized file table".into());
    }
    let mut entries: Vec<(String, &[u8])> = Vec::with_capacity(count);
    let mut total_bytes = 0u64;
    for _ in 0..count {
        let rlen_end = pos
            .checked_add(4)
            .ok_or_else(|| "ARKZ rel_len overflow".to_string())?;
        if rlen_end > raw_blob.len() {
            return Err("ARKZ truncated rel_len".into());
        }
        let rlen = u32::from_le_bytes([raw_blob[pos], raw_blob[pos + 1], raw_blob[pos + 2], raw_blob[pos + 3]]) as usize;
        pos = rlen_end;
        let meta_end = pos
            .checked_add(rlen)
            .and_then(|v| v.checked_add(8))
            .ok_or_else(|| "ARKZ entry metadata overflow".to_string())?;
        if meta_end > raw_blob.len() {
            return Err("ARKZ truncated entry metadata".into());
        }
        let rel = std::str::from_utf8(&raw_blob[pos..pos + rlen])
            .map_err(|_| "ARKZ invalid UTF-8 path".to_string())?
            .to_string();
        if !is_safe_archive_rel_path(&rel) {
            return Err(format!("ARKZ rejected unsafe path: {rel}"));
        }
        pos += rlen;
        let flen_u64 = u64::from_le_bytes([
            raw_blob[pos], raw_blob[pos + 1], raw_blob[pos + 2], raw_blob[pos + 3],
            raw_blob[pos + 4], raw_blob[pos + 5], raw_blob[pos + 6], raw_blob[pos + 7],
        ]);
        let flen = usize::try_from(flen_u64)
            .map_err(|_| "ARKZ file length overflow".to_string())?;
        pos += 8;
        let data_end = pos
            .checked_add(flen)
            .ok_or_else(|| "ARKZ file data overflow".to_string())?;
        if data_end > raw_blob.len() {
            return Err("ARKZ truncated file data".into());
        }
        entries.push((rel, &raw_blob[pos..data_end]));
        total_bytes += flen_u64;
        pos = data_end;
    }
    if pos != raw_blob.len() {
        return Err("ARKZ v1 payload has unexpected trailing bytes".into());
    }
    let rel_refs: Vec<&str> = entries.iter().map(|(r, _)| r.as_str()).collect();
    check_archive_path_collisions(&rel_refs, "ARKZ v1")?;

    let mut staged: Vec<(TempFileGuard, PathBuf)> = Vec::with_capacity(entries.len());
    for (rel, data) in entries {
        let target = ensure_no_symlink_components(dest_dir, &rel)?;
        if let Some(par) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(par).map_err(|e| format!("mkdir {}: {e}", par.display()))?;
        }
        let tg = TempFileGuard::new(unique_tmp_path(&target));
        {
            let mut f = fs::File::create(tg.path()).map_err(|e| format!("create {}: {e}", tg.path().display()))?;
            f.write_all(data).map_err(|e| format!("write {}: {e}", tg.path().display()))?;
            f.sync_all().map_err(|e| format!("sync {}: {e}", tg.path().display()))?;
        }
        staged.push((tg, target));
    }
    let mut committed: Vec<(PathBuf, Option<PathBuf>)> = Vec::with_capacity(staged.len());
    let mut commit_err: Option<String> = None;
    for (mut tg, target) in staged {
        let prev_bak = if fs::symlink_metadata(&target).is_ok_and(|m| !m.file_type().is_symlink() && m.is_file()) {
            let bp = unique_tmp_path(&target);
            match fs::copy(&target, &bp) {
                Ok(_) => Some(bp),
                Err(e) => {
                    commit_err = Some(format!("backup {}: {e}", target.display()));
                    None
                }
            }
        } else {
            None
        };
        if commit_err.is_some() {
            break;
        }
        if let Err(e) = atomic_commit_file(tg.path(), &target) {
            if let Some(ref bp) = prev_bak { remove_file_clear_ro(bp); }
            commit_err = Some(e);
            break;
        }
        tg.disarm();
        committed.push((target, prev_bak));
    }
    if let Some(err) = commit_err {
        for (done_t, done_p) in committed.into_iter().rev() {
            if let Some(bp) = done_p { let _ = atomic_commit_file(&bp, &done_t); }
            else { remove_file_clear_ro(&done_t); }
        }
        return Err(err);
    }
    for (_, prev_bak) in committed {
        if let Some(bp) = prev_bak { remove_file_clear_ro(&bp); }
    }

    let mut sha_hex = String::with_capacity(64);
    for b in actual_sha {
        let _ = write!(sha_hex, "{b:02x}");
    }
    Ok((count, total_bytes, sha_hex))
}

// ============================================================================
// 4. Live Data Efficiency Pre-Flight (BC7/BC6H + PZR1 + Entropy + SHA-256)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct ArkDataPreflightReport {
    pub bc7_exact: bool,
    pub bc7_ratio: f64,
    pub bc7_mb_s: f64,
    pub pzr1_exact: bool,
    pub pzr1_ratio: f64,
    pub pzr1_mb_s: f64,
    pub lz2_exact: bool,
    pub lz2_ratio: f64,
    pub lz2_mb_s: f64,
    pub entropy_ok: bool,
    pub sha256_ok: bool,
    pub all_ok: bool,
    pub summary: String,
}

pub fn run_ark_data_preflight(audit: &ArkHostAudit) -> ArkDataPreflightReport {
    let pool = shared_data_pool();

    // 1. Synthesize 65,536 realistic 16-byte BC7/BC6H texture blocks (1.0 MiB)
    const BLOCKS: usize = 65_536;
    let mut bc7_raw = vec![0u8; BLOCKS * 16];
    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    for b in 0..BLOCKS {
        let base = b * 16;
        bc7_raw[base] = 0x40u8.wrapping_add(((b >> 7) & 0x07) as u8);
        for lane in 1..8 {
            bc7_raw[base + lane] = ((b >> 3) as u8).wrapping_add((lane * 3) as u8);
        }
        for lane in 8..16 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            bc7_raw[base + lane] = ((rng & 0x3F) as u8) | ((b & 1) as u8);
        }
    }
    let tb0 = Instant::now();
    let bc7_enc = supercompress_bc7_blocks(&bc7_raw, &pool);
    let bc7_dec = decompress_bc7_blocks(&bc7_enc, &pool).unwrap_or_default();
    let bc7_ms = tb0.elapsed().as_secs_f64() * 1000.0;
    let bc7_exact = bc7_dec == bc7_raw;
    let bc7_ratio = if bc7_enc.is_empty() { 1.0 } else { bc7_raw.len() as f64 / bc7_enc.len() as f64 };
    let bc7_mb_s = (bc7_raw.len() as f64 / (1024.0 * 1024.0)) / (bc7_ms / 1000.0).max(1e-6);

    // 2. Synthesize 512 KiB structured ASA save/INI fixture for PZR1 round-trip
    let sample_row = b"DinoClass=Rex_Character_BP_C;Level=150;HP=12400;Stam=1680;Melee=425;Pos=(1024,2048,512)\r\n";
    let mut save_raw = Vec::with_capacity(512 * 1024);
    while save_raw.len() + sample_row.len() <= 512 * 1024 {
        save_raw.extend_from_slice(sample_row);
    }
    let tp0 = Instant::now();
    let save_enc = encode_parallel_rans_32way(&save_raw, &pool);
    let save_dec = decode_parallel_rans_32way(&save_enc, &pool).unwrap_or_default();
    let pzr_ms = tp0.elapsed().as_secs_f64() * 1000.0;
    let pzr1_exact = save_dec == save_raw;
    let pzr1_ratio = if save_enc.is_empty() { 1.0 } else { save_raw.len() as f64 / save_enc.len() as f64 };
    let pzr1_mb_s = (save_raw.len() as f64 / (1024.0 * 1024.0)) / (pzr_ms / 1000.0).max(1e-6);

    // 2b. PTZ-LZ2 (3-rep-offset split-stream) lossless benchmark on the same 512 KiB save fixture
    let tl0 = Instant::now();
    let lz2_enc = ptz_lz2_encode(&save_raw, 2);
    let lz2_dec = ptz_lz2_decode(&lz2_enc, save_raw.len()).unwrap_or_default();
    let lz2_ms = tl0.elapsed().as_secs_f64() * 1000.0;
    let lz2_exact = lz2_dec == save_raw;
    let lz2_ratio = if lz2_enc.is_empty() { 1.0 } else { save_raw.len() as f64 / lz2_enc.len() as f64 };
    let lz2_mb_s = (save_raw.len() as f64 / (1024.0 * 1024.0)) / (lz2_ms / 1000.0).max(1e-6);

    // 3. Entropy classifier check (low-entropy text vs high-entropy PRNG noise)
    let low_scan = scan_bytes_entropy_class(&save_raw[..4096]);
    let mut noise = vec![0u8; 4096];
    for b in &mut noise {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (rng >> 56) as u8;
    }
    let hi_scan = scan_bytes_entropy_class(&noise);
    let entropy_ok = low_scan.class == EntropyClass::CompressibleLzx
        && hi_scan.class == EntropyClass::SkipAlreadyCompressed;

    // 4. NIST FIPS 180-4 SHA-256 vector check ("abc")
    let sha256_ok = ark_sha256_hex(b"abc")
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    let all_ok = bc7_exact && pzr1_exact && lz2_exact && entropy_ok && sha256_ok;
    let mut s = String::new();
    let _ = writeln!(s, "=== ArkBoost v{ARK_BOOST_VERSION} — Data Efficiency, PZR1 & PTZ-LZ2 Pre-Flight ===");
    let _ = writeln!(
        s,
        "Storage      : {} | QD={} | Free={:.1} GB",
        audit.storage_kind.label(), audit.storage_qd, audit.storage_free_gb
    );
    let _ = writeln!(
        s,
        "BC7/BC6H 1MB : exact={bc7_exact} | ratio={bc7_ratio:.2}x | {bc7_mb_s:.1} MB/s (RT={bc7_ms:.1} ms)"
    );
    let _ = writeln!(
        s,
        "PZR1 512KB   : exact={pzr1_exact} | ratio={pzr1_ratio:.2}x | {pzr1_mb_s:.1} MB/s (RT={pzr_ms:.1} ms)"
    );
    let _ = writeln!(
        s,
        "PTZ-LZ2 512KB: exact={lz2_exact} | ratio={lz2_ratio:.2}x | {lz2_mb_s:.1} MB/s (RT={lz2_ms:.1} ms)"
    );
    let _ = writeln!(
        s,
        "Entropy Gate : ok={entropy_ok} (text={:.2} b/B -> LZX, noise={:.2} b/B -> SKIP)",
        low_scan.entropy_bits, hi_scan.entropy_bits
    );
    let _ = writeln!(
        s,
        "SHA-256 NIST : ok={sha256_ok} | all_ok={all_ok}"
    );
    ArkDataPreflightReport {
        bc7_exact,
        bc7_ratio,
        bc7_mb_s,
        pzr1_exact,
        pzr1_ratio,
        pzr1_mb_s,
        lz2_exact,
        lz2_ratio,
        lz2_mb_s,
        entropy_ok,
        sha256_ok,
        all_ok,
        summary: s,
    }
}

/// Exports a reversible PowerShell OS Memory-Compression / PCIe ASPM / Pagefile hygiene helper.
pub fn export_ark_sys_hygiene_script(
    out_dir: &Path,
    audit: &ArkHostAudit,
    plan: &ArkBoostPlan,
) -> Result<String, String> {
    let script_path = out_dir.join("apply_ark_sys_hygiene.ps1");
    let rec_pf_gb = if audit.ram_mb > 0 && audit.ram_mb <= 16_500 { 24 } else { 16 };
    let aspm_block = "  $onBatt = $false\r\n\
         try { $bs = Get-CimInstance -Namespace root/wmi -ClassName BatteryStatus -ErrorAction SilentlyContinue | Select-Object -First 1; if ($bs -and -not $bs.PowerOnline) { $onBatt = $true } } catch {}\r\n\
         if ($onBatt) {\r\n\
           Write-Output 'Host is currently on battery - skipping PCIe ASPM=0 to preserve battery life'\r\n\
         } else {\r\n\
           $schemeLine = (powercfg /getactivescheme 2>$null | Select-Object -First 1)\r\n\
           $schemeGuid = if ($schemeLine -match '([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})') { $matches[1] } else { '' }\r\n\
           $aspmBak = if ($schemeGuid) { Join-Path $bakDir \"prior_ac_aspm_$schemeGuid.txt\" } else { '' }\r\n\
           if ($schemeGuid -and $aspmBak -and (Test-NoReparse $aspmBak) -and -not (Test-Path $aspmBak)) {\r\n\
             $hexMatches = @(powercfg /query $schemeGuid 501a4d13-42af-4429-9fd1-a8218c268e20 ee12f906-d277-404b-b6da-e5fa1a576df5 2>$null | Where-Object { $_ -match '[:\\uFF1A]\\s*0x([0-9a-fA-F]{8})\\s*$' } | ForEach-Object { if ($_ -match '0x([0-9a-fA-F]{8})\\s*$') { [Convert]::ToInt32($matches[1], 16) } })\r\n\
             if ($hexMatches.Count -ge 2) { Set-Content -Path $aspmBak -Value \"$schemeGuid=$($hexMatches[$hexMatches.Count - 2])\" -Encoding ASCII }\r\n\
           }\r\n\
           if ($schemeGuid -and $aspmBak -and (Test-Path $aspmBak)) {\r\n\
             powercfg /setacvalueindex $schemeGuid 501a4d13-42af-4429-9fd1-a8218c268e20 ee12f906-d277-404b-b6da-e5fa1a576df5 0 | Out-Null\r\n\
             if ($LASTEXITCODE -ne 0) { Write-Output 'Note: PCIe ASPM setting unavailable (Modern Standby / S0ix system)' } else { powercfg /setactive $schemeGuid | Out-Null }\r\n\
           }\r\n\
         }\r\n";
    let body = format!(
        "\u{FEFF}param([switch]$Revert)\r\n\
         # ArkBoost v{ARK_BOOST_VERSION} - Reversible OS Memory/PCIe/MMCSS/Pagefile Hygiene Helper\r\n\
         # Review carefully before running in an elevated PowerShell window.\r\n\
         $ErrorActionPreference = 'Continue'\r\n\
         if ([Environment]::Is64BitOperatingSystem -and -not [Environment]::Is64BitProcess) {{ Write-Error 'Run from 64-bit PowerShell.'; exit 1 }}\r\n\
         $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\r\n\
         if (-not $isAdmin) {{ Write-Error 'Run this script in an elevated (Administrator) PowerShell window.'; exit 1 }}\r\n\
         $bakDir = Join-Path $env:SystemRoot 'System32\\ArkBoostBak'\r\n\
         function Test-NoReparse([string]$p) {{ if (-not (Test-Path $p)) {{ return $true }}; $it = Get-Item -Force $p -ErrorAction SilentlyContinue; return ($null -ne $it -and -not ($it.Attributes -band [IO.FileAttributes]::ReparsePoint)) }}\r\n\
         if (-not (Test-NoReparse $bakDir)) {{ Write-Error 'Refusing reparse point backup directory.'; exit 1 }}\r\n\
         $mmcssBak = Join-Path $bakDir 'prior_mmcss_games.txt'\r\n\
         $mmBak = Join-Path $bakDir 'prior_mmagent_mc.txt'\r\n\
         $mmcssKey = 'HKLM:\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Multimedia\\SystemProfile\\Tasks\\Games'\r\n\
         $allowedMmcss = @('GPU Priority', 'Priority', 'Scheduling Category', 'SFIO Priority')\r\n\
         if ($Revert) {{\r\n\
           $activeLine = (powercfg /getactivescheme 2>$null | Select-Object -First 1)\r\n\
           $activeGuid = if ($activeLine -match '([0-9a-fA-F]{{8}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{12}})') {{ $matches[1] }} else {{ '' }}\r\n\
           $aspmBaks = @(Get-ChildItem -Path $bakDir -Filter 'prior_ac_aspm_*.txt' -File -ErrorAction SilentlyContinue)\r\n\
           if ($aspmBaks.Count -eq 0) {{ Write-Output 'No saved ASPM baseline found - skipping ASPM revert' }}\r\n\
           foreach ($bf in $aspmBaks) {{\r\n\
             if (-not (Test-NoReparse $bf.FullName)) {{ continue }}\r\n\
             $rawAspm = Get-Content $bf.FullName -Raw\r\n\
             $rawAspm = if ($null -eq $rawAspm) {{ '' }} else {{ $rawAspm.Trim() }}\r\n\
             $sp = $rawAspm -split '=', 2\r\n\
             $aspmOk = $false\r\n\
             if ($sp.Count -eq 2 -and $sp[0] -match '^[0-9a-fA-F-]{{36}}$' -and $sp[1] -match '^[0-2]$') {{\r\n\
               powercfg /setacvalueindex $sp[0] 501a4d13-42af-4429-9fd1-a8218c268e20 ee12f906-d277-404b-b6da-e5fa1a576df5 $sp[1] | Out-Null\r\n\
               if ($LASTEXITCODE -eq 0) {{\r\n\
                 $aspmOk = $true\r\n\
                 if ($activeGuid -and $sp[0].Equals($activeGuid, [StringComparison]::OrdinalIgnoreCase)) {{ powercfg /setactive $sp[0] | Out-Null; $aspmOk = ($LASTEXITCODE -eq 0) }}\r\n\
               }}\r\n\
             }}\r\n\
             if ($aspmOk) {{ Remove-Item -Force $bf.FullName -ErrorAction SilentlyContinue }}\r\n\
           }}\r\n\
           if ((Test-Path $mmBak) -and (Test-NoReparse $mmBak)) {{\r\n\
             $rawMc = Get-Content $mmBak -Raw\r\n\
             $prevMc = if ($null -eq $rawMc) {{ '' }} else {{ $rawMc.Trim() }}\r\n\
             try {{\r\n\
               if ($prevMc -eq 'False') {{ Disable-MMAgent -MemoryCompression -ErrorAction Stop | Out-Null }}\r\n\
               elseif ($prevMc -eq 'True') {{ Enable-MMAgent -MemoryCompression -ErrorAction Stop | Out-Null }}\r\n\
               Remove-Item -Force $mmBak -ErrorAction SilentlyContinue\r\n\
             }} catch {{}}\r\n\
           }}\r\n\
           if ((Test-Path $mmcssBak) -and (Test-NoReparse $mmcssBak)) {{\r\n\
             if (-not (Test-Path $mmcssKey)) {{ Write-Warning 'MMCSS Games key missing; keeping backup.' }} else {{\r\n\
               $allOk = $true\r\n\
               Get-Content $mmcssBak | ForEach-Object {{\r\n\
                 $parts = $_ -split '=', 2\r\n\
                 if ($parts.Count -eq 2 -and ($allowedMmcss -contains $parts[0])) {{\r\n\
                   try {{\r\n\
                     if ($parts[1] -eq '<ABSENT>') {{\r\n\
                       Remove-ItemProperty -Path $mmcssKey -Name $parts[0] -ErrorAction SilentlyContinue\r\n\
                     }} elseif ($parts[0] -in @('GPU Priority', 'Priority')) {{\r\n\
                       Set-ItemProperty -Path $mmcssKey -Name $parts[0] -Value ([int]$parts[1]) -Type DWord -ErrorAction Stop\r\n\
                     }} else {{\r\n\
                       Set-ItemProperty -Path $mmcssKey -Name $parts[0] -Value $parts[1] -Type String -ErrorAction Stop\r\n\
                     }}\r\n\
                   }} catch {{ $allOk = $false }}\r\n\
                 }}\r\n\
               }}\r\n\
               if ($allOk) {{ Remove-Item -Force $mmcssBak -ErrorAction SilentlyContinue }}\r\n\
             }}\r\n\
           }}\r\n\
           Write-Output 'SYS_HYGIENE_REVERT_DONE'\r\n\
         }} else {{\r\n\
           if (-not (Test-Path $bakDir)) {{ New-Item -ItemType Directory -Force -Path $bakDir | Out-Null }}\r\n\
           if (-not (Test-NoReparse $bakDir)) {{ Write-Error 'Refusing reparse point backup directory.'; exit 1 }}\r\n\
           if ((Test-NoReparse $mmBak) -and -not (Test-Path $mmBak)) {{\r\n\
             try {{ $mc = (Get-MMAgent -ErrorAction Stop).MemoryCompression; Set-Content -Path $mmBak -Value $mc -Encoding ASCII }} catch {{}}\r\n\
           }}\r\n\
           try {{ Enable-MMAgent -MemoryCompression -ErrorAction Stop | Out-Null }} catch {{}}\r\n\
{aspm_block}\
           if ((Test-Path $mmcssKey) -and (Test-NoReparse $mmcssBak)) {{\r\n\
             if (-not (Test-Path $mmcssBak)) {{\r\n\
               $cur = Get-ItemProperty -Path $mmcssKey -ErrorAction SilentlyContinue\r\n\
               if ($cur) {{\r\n\
                 $propNames = $cur.PSObject.Properties.Name\r\n\
                 $lines = foreach ($nm in $allowedMmcss) {{\r\n\
                   if ($propNames -contains $nm) {{ \"$nm=$($cur.$nm)\" }} else {{ \"$nm=<ABSENT>\" }}\r\n\
                 }}\r\n\
                 $lines | Set-Content -Path $mmcssBak -Encoding ASCII\r\n\
               }}\r\n\
             }}\r\n\
             if (Test-Path $mmcssBak) {{\r\n\
               Set-ItemProperty -Path $mmcssKey -Name 'GPU Priority' -Value 8 -Type DWord -ErrorAction SilentlyContinue\r\n\
               Set-ItemProperty -Path $mmcssKey -Name 'Priority' -Value 6 -Type DWord -ErrorAction SilentlyContinue\r\n\
               Set-ItemProperty -Path $mmcssKey -Name 'Scheduling Category' -Value 'High' -Type String -ErrorAction SilentlyContinue\r\n\
               Set-ItemProperty -Path $mmcssKey -Name 'SFIO Priority' -Value 'High' -Type String -ErrorAction SilentlyContinue\r\n\
             }}\r\n\
           }}\r\n\
           Write-Output 'Recommended fixed pagefile size: {rec_pf_gb} GB (host RAM={} MB, current pagefile={} MB)'\r\n\
           Write-Output 'Recommended IpNetDriver MaxClientRate: {} B/s'\r\n\
           Write-Output 'Recommended NVIDIA Shader Cache Size: >=10 GB when >=30 GB free (NVIDIA App/Control Panel -> Manage 3D Settings)'\r\n\
           Write-Output 'Optional NTFS fast-metadata tip (elevated): fsutil behavior set disablelastaccess 1'\r\n\
           Write-Output 'SYS_HYGIENE_APPLY_DONE'\r\n\
         }}\r\n",
        audit.ram_mb, audit.sys_env.pagefile_mb, plan.net_max_client_rate
    );
    write_atomic_bytes(&script_path, body.as_bytes())?;
    Ok(script_path.display().to_string())
}

// ============================================================================
// 5. DevKit / UE 5.5 Data Efficiency Header (`HyperDataPzr1.h`)
// ============================================================================

pub const HYPER_ARK_DATA_PZR1_H: &str = r#"// ArkHyperPathMod v2.9.0 — BC7/BC6H Plane De-Interleaver, 3-Probe Entropy Gate & Zen DDC Guide
// Single-Player / Unofficial ARK DevKit (UE 5.5) only — zero external dependencies.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

namespace HyperData {

enum class EEntropyClass : uint8_t {
    CompressibleLzx = 0,     // H <= 5.45 bits/byte (logs, text, raw assets)
    HotAssetXpress8k = 1,    // 5.45 < H <= 6.85 bits/byte (fast multi-GB/s decode)
    SkipAlreadyCompressed = 2 // H > 6.85 bits/byte (skip to save SSD TBW)
};

// Reorders 16-byte GPU BC7/BC6H texture blocks into 16 planar streams with delta-coded
// mode/endpoint lanes (0..7) prior to entropy coding (typically 1.3x-2.0x lossless shrink).
inline void DeinterleaveBc7Blocks(const uint8_t* RawBlocks, uint32_t NumBlocks, std::vector<uint8_t>& OutPlanar) {
    OutPlanar.resize(static_cast<size_t>(NumBlocks) * 16u);
    for (uint32_t Lane = 0; Lane < 16u; ++Lane) {
        const size_t Base = static_cast<size_t>(Lane) * NumBlocks;
        uint8_t Prev = 0u;
        for (uint32_t B = 0; B < NumBlocks; ++B) {
            const uint8_t V = RawBlocks[static_cast<size_t>(B) * 16u + Lane];
            if (Lane < 8u) {
                OutPlanar[Base + B] = static_cast<uint8_t>(V - Prev);
                Prev = V;
            } else {
                OutPlanar[Base + B] = V;
            }
        }
    }
}

// Fast Shannon entropy classifier for skipping pre-compressed Oodle/IoStore/video blobs.
inline EEntropyClass ClassifyEntropy(const uint8_t* Sample, size_t Len) noexcept {
    if (!Sample || Len == 0u) return EEntropyClass::SkipAlreadyCompressed;
    uint32_t Hist[256] = {};
    for (size_t i = 0; i < Len; ++i) ++Hist[Sample[i]];
    const double InvN = 1.0 / static_cast<double>(Len);
    double H = 0.0;
    for (uint32_t c : Hist) {
        if (c > 0u) {
            const double P = static_cast<double>(c) * InvN;
            H -= P * std::log2(P);
        }
    }
    if (H > 6.85) return EEntropyClass::SkipAlreadyCompressed;
    if (H <= 5.45) return EEntropyClass::CompressibleLzx;
    return EEntropyClass::HotAssetXpress8k;
}

// Zen Local DDC SSD Relocation snippet for Config/DefaultEngine.ini (UE 5.4-5.7 DevKit):
//   [Zen.AutoLaunch]
//   DataPath=D:/ARK_DDC/Zen

} // namespace HyperData
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ark_boost_core::probe_ark_host;

    #[test]
    fn sha256_matches_nist_vectors_and_arkz_v2_dedup_roundtrip_is_exact() {
        assert_eq!(
            ark_sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            ark_sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            ark_sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(ark_sha256(&[0u8; 64]).len(), 32);
        let dir = std::env::temp_dir().join(format!("ark_save_v2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let src = dir.join("src");
        let dst = dir.join("dst");
        fs::create_dir_all(src.join("Cluster")).expect("mkdir");
        let sample = "Dino=Rex;Lvl=150;HP=12000;Pos=(100,200,300)\r\n".repeat(7_000);
        fs::write(src.join("TheIsland.ark"), &sample).expect("write ark 1");
        fs::write(src.join("TheIsland_Copy.ark"), &sample).expect("write ark 2");
        fs::write(src.join("Cluster").join("player.arkprofile"), b"PROFILE_DATA_1234567890").expect("write prof");

        let arc = dir.join("world.arkz");
        let rep = backup_ark_saves_pzr1(&src, &arc).expect("backup");
        assert_eq!(rep.files_packed, 3);
        assert!(rep.dedup_chunks > 0, "expected chunk-level deduplication");
        assert!(rep.ratio > 8.0, "expected ARKZ v2 PTZ-LZ2+DEDUP ratio > 8x, got {:.2}", rep.ratio);

        let (cnt, bytes, sha_r) = restore_ark_saves_pzr1(&arc, &dst).expect("restore");
        assert_eq!(cnt, 3);
        assert_eq!(bytes, rep.raw_bytes);
        assert_eq!(sha_r, rep.sha256_hex);
        assert_eq!(fs::read_to_string(dst.join("TheIsland.ark")).expect("read 1"), sample);
        assert_eq!(fs::read_to_string(dst.join("TheIsland_Copy.ark")).expect("read 2"), sample);

        // Tamper test 1: flip 1 byte inside chunk payload -> must reject cleanly
        let mut tampered_c = fs::read(&arc).expect("read arc");
        tampered_c[60] ^= 0xFF;
        fs::write(&arc, &tampered_c).expect("write tampered chunk");
        assert!(restore_ark_saves_pzr1(&arc, &dir.join("bad_c")).is_err());

        // Tamper test 2: flip last byte inside manifest -> must reject cleanly
        let mut tampered_m = tampered_c;
        tampered_m[60] ^= 0xFF;
        let last = tampered_m.len() - 1;
        tampered_m[last] ^= 0xFF;
        fs::write(&arc, &tampered_m).expect("write tampered manifest");
        assert!(restore_ark_saves_pzr1(&arc, &dir.join("bad_m")).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fastcdc_preserves_dedup_after_head_insertion() {
        let mut seed: u64 = 0x5A17_2B3C_4D5E_6F71;
        let mut base = vec![0u8; 700 * 1024];
        for b in &mut base {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *b = (seed & 0xFF) as u8;
        }
        let mut shifted = Vec::with_capacity(base.len() + 37);
        shifted.extend_from_slice(b"ARK_SAVE_HEADER_SHIFT_37_BYTES_EXACT!");
        shifted.extend_from_slice(&base);

        let dir = std::env::temp_dir().join(format!("ark_fastcdc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let src = dir.join("src");
        let dst = dir.join("dst");
        fs::create_dir_all(&src).expect("mkdir");
        fs::write(src.join("IslandA.ark"), &base).expect("write A");
        fs::write(src.join("IslandB.ark"), &shifted).expect("write B");

        let arc = dir.join("cdc.arkz");
        let rep = backup_ark_saves_pzr1(&src, &arc).expect("backup");
        assert_eq!(rep.codec, "ARKZ2-FASTCDC-LZ2+DEDUP");
        assert!(rep.dedup_chunks >= 2, "expected FastCDC re-sync dedup chunks >= 2, got {}", rep.dedup_chunks);
        assert!(rep.dedup_saved_bytes > 350_000, "expected >350 KB saved despite 37-byte shift, got {}", rep.dedup_saved_bytes);

        let (cnt, bytes, _) = restore_ark_saves_pzr1(&arc, &dst).expect("restore");
        assert_eq!(cnt, 2);
        assert_eq!(bytes, rep.raw_bytes);
        assert_eq!(fs::read(dst.join("IslandA.ark")).expect("read A"), base);
        assert_eq!(fs::read(dst.join("IslandB.ark")).expect("read B"), shifted);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bc7_supercompression_lz2_and_entropy_scanner_work_losslessly() {
        let a = probe_ark_host();
        let pf = run_ark_data_preflight(&a);
        assert!(pf.all_ok, "data preflight failed:\n{}", pf.summary);
        assert!(pf.bc7_exact && pf.pzr1_exact && pf.lz2_exact && pf.entropy_ok && pf.sha256_ok);
        assert!(pf.bc7_ratio > 1.2);
        assert!(pf.pzr1_ratio > 1.50, "expected order-0 PZR1 ratio > 1.50x, got {:.2}", pf.pzr1_ratio);
        assert!(pf.lz2_ratio > 10.0, "expected PTZ-LZ2 ratio > 10x, got {:.2}", pf.lz2_ratio);

        let dir = std::env::temp_dir().join(format!("ark_wof_scan_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("notes.log"), "ARK log line repeated ok\n".repeat(400)).expect("write log");
        let mut hdr = vec![0u8; 96];
        hdr[0..16].copy_from_slice(b"-==--==--==--==-");
        hdr[16] = 6;
        hdr[36..40].copy_from_slice(&1u32.to_le_bytes()); // Oodle compressed
        hdr[44..48].copy_from_slice(&65_536u32.to_le_bytes());
        hdr[80] = 0x01;
        fs::write(dir.join("pack.utoc"), &hdr).expect("write utoc");
        fs::write(dir.join("pack.ucas"), "compressible placeholder\n".repeat(200)).expect("write ucas");
        let rep = scan_ark_storage_entropy(&dir, 64);
        assert_eq!(rep.lzx_files, 1);
        assert!(rep.skipped_files >= 1, "expected Oodle-compressed .ucas to be skipped");
        let script = export_ark_wof_compression_script(&dir, &rep).expect("script");
        let script_txt = fs::read_to_string(&script).expect("read script");
        assert!(script_txt.contains("/exe:lzx") && script_txt.contains("WOF_REVERT_DONE"));

        let plan = crate::ark_boost_core::solve_ark_boost_plan_full(
            &a,
            crate::ark_boost_core::ArkBoostMode::Auto,
            crate::ark_boost_core::ArkPolicyMode::MultiplayerSafe,
            crate::ark_boost_core::ArkUpscaler::Tsr,
            crate::ark_boost_core::ArkFrameGenMode::Auto,
        );
        let hy = export_ark_sys_hygiene_script(&dir, &a, &plan).expect("hygiene script");
        let hy_txt = fs::read_to_string(&hy).expect("read hygiene");
        assert!(hy_txt.contains("MemoryCompression") && hy_txt.contains("SYS_HYGIENE_REVERT_DONE"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn arkz_v2_handles_zero_byte_files_self_exclusion_and_readonly_restore() {
        let dir = std::env::temp_dir().join(format!("ark_edge_v2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let src = dir.join("src");
        let dst = dir.join("dst");
        fs::create_dir_all(&src).expect("mkdir src");
        fs::write(src.join("empty.ini"), b"").expect("write empty");
        fs::write(src.join("real.ini"), b"[SystemSettings]\r\nKey=1\r\n").expect("write real");

        // Place archive inside src_dir with a .bak extension to verify self-exclusion.
        let arc_in_src = src.join("self_backup.bak");
        let rep = backup_ark_saves_pzr1(&src, &arc_in_src).expect("backup");
        assert_eq!(rep.files_packed, 2);

        // Pre-create read-only destination file and verify atomic restore overwrites cleanly.
        fs::create_dir_all(&dst).expect("mkdir dst");
        let ro_target = dst.join("real.ini");
        fs::write(&ro_target, b"OLD").expect("write old");
        let mut perms = fs::metadata(&ro_target).expect("meta").permissions();
        perms.set_readonly(true);
        fs::set_permissions(&ro_target, perms).expect("set ro");

        let (cnt, bytes, _) = restore_ark_saves_pzr1(&arc_in_src, &dst).expect("restore");
        assert_eq!(cnt, 2);
        assert_eq!(bytes, rep.raw_bytes);
        assert_eq!(fs::read(dst.join("empty.ini")).expect("read empty"), b"");
        assert_eq!(
            fs::read_to_string(&ro_target).expect("read real"),
            "[SystemSettings]\r\nKey=1\r\n"
        );
        // Zero leaked .tmp.* files anywhere in dst or src
        for ent in fs::read_dir(&dst).expect("rd").flatten() {
            assert!(!ent.file_name().to_string_lossy().contains(".tmp."));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn arkz_v2_rejects_oom_overflow_and_windows_reserved_paths() {
        assert!(!is_safe_archive_rel_path("CON"));
        assert!(!is_safe_archive_rel_path("dir/nul.ini"));
        assert!(!is_safe_archive_rel_path("COM1.ark"));
        assert!(!is_safe_archive_rel_path("LPT9"));
        assert!(!is_safe_archive_rel_path("bad<name>.ini"));
        assert!(!is_safe_archive_rel_path("trailingdot./a.ini"));
        assert!(!is_safe_archive_rel_path("trailingspace /a.ini"));
        assert!(is_safe_archive_rel_path("Cluster/TheIsland.ark"));

        // Craft valid SHA-256 manifest claiming huge unique_count=0xFFFFFFFF -> must reject without OOM.
        let dir = std::env::temp_dir().join(format!("ark_oom_v2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let arc = dir.join("evil.arkz");
        let mut manifest = Vec::new();
        manifest.extend_from_slice(&0u32.to_le_bytes());
        manifest.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let sha = ark_sha256(&manifest);
        let mut blob = Vec::new();
        blob.extend_from_slice(&ARKZ_MAGIC);
        blob.extend_from_slice(&ARKZ_VERSION_V2.to_le_bytes());
        blob.extend_from_slice(&16u64.to_le_bytes());
        blob.extend_from_slice(&(manifest.len() as u32).to_le_bytes());
        blob.extend_from_slice(&sha);
        blob.extend_from_slice(&manifest);
        fs::write(&arc, &blob).expect("write evil");
        assert!(restore_ark_saves_pzr1(&arc, &dir.join("out")).is_err());

        // Overflow manifest offset must also reject cleanly.
        let mut ov = blob;
        ov[8..16].copy_from_slice(&(u64::MAX - 4).to_le_bytes());
        fs::write(&arc, &ov).expect("write ov");
        assert!(restore_ark_saves_pzr1(&arc, &dir.join("out2")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn arkz_v2_roundtrips_unicode_filenames_losslessly() {
        let dir = std::env::temp_dir().join(format!("ark_unicode_v2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let src = dir.join("src");
        let dst = dir.join("dst");
        fs::create_dir_all(src.join("Cluster")).expect("mkdir src");
        let fname = "Über_Save_日本語.ark";
        let payload = b"UNICODE_SAVE_PAYLOAD_ARK_V2_OK_1234567890";
        fs::write(src.join("Cluster").join(fname), payload).expect("write unicode");
        let arc = dir.join("uni.arkz");
        let rep = backup_ark_saves_pzr1(&src, &arc).expect("backup");
        assert_eq!(rep.files_packed, 1);
        let (cnt, bytes, sha_r) = restore_ark_saves_pzr1(&arc, &dst).expect("restore");
        assert_eq!(cnt, 1);
        assert_eq!(bytes, payload.len() as u64);
        assert_eq!(sha_r, rep.sha256_hex);
        assert_eq!(fs::read(dst.join("Cluster").join(fname)).expect("read uni"), payload);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn arkz_v2_rejects_dir_archive_and_file_dest_upfront() {
        let dir = std::env::temp_dir().join(format!("ark_guard_v2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let src = dir.join("src");
        let existing_dir = dir.join("already_dir");
        fs::create_dir_all(&src).expect("mkdir src");
        fs::create_dir_all(&existing_dir).expect("mkdir existing");
        fs::write(src.join("save.ini"), b"A=1\r\n").expect("write save");

        assert!(backup_ark_saves_pzr1(&src, &existing_dir).is_err());

        let arc = dir.join("ok.arkz");
        backup_ark_saves_pzr1(&src, &arc).expect("backup ok");
        let regular_file = dir.join("not_a_dir.txt");
        fs::write(&regular_file, b"hello").expect("write file");
        assert!(restore_ark_saves_pzr1(&existing_dir, &dir.join("out")).is_err());
        assert!(restore_ark_saves_pzr1(&arc, &regular_file).is_err());

        for ent in fs::read_dir(&dir).expect("rd").flatten() {
            assert!(!ent.file_name().to_string_lossy().contains(".tmp."));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sha256_hardware_shani_matches_scalar_across_all_block_boundaries() {
        let mut seed: u64 = 0xC0FF_EE12_3456_789B;
        for &len in &[0usize, 1, 55, 56, 63, 64, 65, 127, 128, 1024, 262_144] {
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *b = (seed & 0xFF) as u8;
            }
            assert_eq!(ark_sha256(&buf), ark_sha256_scalar(&buf), "SHA-256 mismatch at len={len}");
        }
    }

    #[test]
    fn backup_bare_relative_filename_excludes_itself_on_second_run() {
        let dir = std::env::temp_dir().join(format!("ark_bare_excl_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(dir.join("real.ini"), b"[SystemSettings]\r\nKeep=1\r\n").expect("write real");

        static CWD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = CWD_LOCK.lock().expect("cwd lock");
        let prev = std::env::current_dir().expect("cur dir");
        std::env::set_current_dir(&dir).expect("chdir");
        let r1 = backup_ark_saves_pzr1(Path::new("."), Path::new("bare_self.bak"));
        let r2 = backup_ark_saves_pzr1(Path::new("."), Path::new("bare_self.bak"));
        let _ = std::env::set_current_dir(&prev);
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(r1.expect("first backup").files_packed, 1);
        assert_eq!(r2.expect("second backup").files_packed, 1);
    }

    #[test]
    fn arkz_v2_parallel_restore_multi_chunk_unique_world_and_corrupt_mid_batch() {
        let dir = std::env::temp_dir().join(format!("ark_par_restore_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let src = dir.join("src");
        let dst = dir.join("dst");
        fs::create_dir_all(&src).expect("mkdir src");
        // Build a 4.5 MiB pseudo-random unique world (>20 unique FastCDC chunks, no dedup).
        let mut seed: u64 = 0x1357_9BDF_2468_ACE1;
        let mut world = vec![0u8; 4_718_592];
        for b in &mut world {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *b = (seed & 0xFF) as u8;
        }
        fs::write(src.join("UniqueWorld.ark"), &world).expect("write world");

        let arc = dir.join("unique.arkz");
        let rep = backup_ark_saves_pzr1(&src, &arc).expect("backup");
        assert!(rep.unique_chunks >= 18, "expected >= 18 unique chunks, got {}", rep.unique_chunks);
        assert_eq!(rep.dedup_chunks, 0);

        let (cnt, bytes, sha_r) = restore_ark_saves_pzr1(&arc, &dst).expect("parallel restore");
        assert_eq!(cnt, 1);
        assert_eq!(bytes, world.len() as u64);
        assert_eq!(sha_r, rep.sha256_hex);
        assert_eq!(fs::read(dst.join("UniqueWorld.ark")).expect("read restored"), world);

        // Corrupt a byte deep inside a middle chunk and ensure restore aborts cleanly with zero .tmp files.
        let mut bad = fs::read(&arc).expect("read arc");
        let mid = bad.len() / 2;
        bad[mid] ^= 0x5A;
        fs::write(&arc, &bad).expect("write bad");
        let bad_dst = dir.join("bad_dst");
        assert!(restore_ark_saves_pzr1(&arc, &bad_dst).is_err());
        if bad_dst.is_dir() {
            for ent in fs::read_dir(&bad_dst).expect("rd").flatten() {
                assert!(!ent.file_name().to_string_lossy().contains(".tmp."));
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn deep_audit_reserved_names_and_script_revert_safety() {
        assert!(is_windows_reserved_name("CON .ini"));
        assert!(is_windows_reserved_name("CONIN$"));
        assert!(is_windows_reserved_name("COM\u{00B9}.txt"));
        assert!(!is_windows_reserved_name("CONFIG.ini"));

        let dir = std::env::temp_dir().join(format!("ark_scripts_audit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let rep = ArkStorageEntropyReport {
            root: dir.clone(),
            files_scanned: 1,
            total_mb: 1.0,
            xpress_files: 1,
            xpress_mb: 1.0,
            xpress_paths: vec![dir.join("sample.dat")],
            ..ArkStorageEntropyReport::default()
        };
        let wof_p = export_ark_wof_compression_script(&dir, &rep).expect("wof script");
        let wof_txt = fs::read_to_string(&wof_p).expect("read wof");
        assert!(wof_txt.contains("compact.exe /u /exe"), "WOF revert missing /u /exe:\n{wof_txt}");

        let audit = crate::ark_boost_core::ArkHostAudit {
            ram_mb: 16_384,
            ..crate::ark_boost_core::ArkHostAudit::default()
        };
        let plan = crate::ark_boost_core::solve_ark_boost_plan_for(
            &audit,
            crate::ark_boost_core::ArkBoostMode::Auto,
            crate::ark_boost_core::ArkPolicyMode::MultiplayerSafe,
            crate::ark_boost_core::ArkUpscaler::Tsr,
        );
        let hyg_p = export_ark_sys_hygiene_script(&dir, &audit, &plan).expect("hygiene script");
        let hyg_txt = fs::read_to_string(&hyg_p).expect("read hyg");
        assert!(hyg_txt.contains("-in @('GPU Priority', 'Priority')"), "SFIO Priority guard missing:\n{hyg_txt}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn arkz_unicode_collision_zipbomb_cap_and_rollback() {
        // 1. Unicode case collision must be caught.
        let err = check_archive_path_collisions(&["Årk/save.ark", "årk/save.ark"], "ARKZ v2");
        assert!(err.is_err(), "expected Unicode case collision error");

        // 2. Zip-bomb cap (> 4 GiB) must reject before creating any output file.
        let dir = std::env::temp_dir().join(format!("ark_zipbomb_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let arc = dir.join("bomb.arkz");
        let dst = dir.join("out");
        let mut manifest = Vec::new();
        manifest.extend_from_slice(&1u32.to_le_bytes()); // file_count = 1
        manifest.extend_from_slice(&0u32.to_le_bytes()); // unique_count = 0
        let rel = b"save.ark";
        manifest.extend_from_slice(&(rel.len() as u32).to_le_bytes());
        manifest.extend_from_slice(rel);
        manifest.extend_from_slice(&(MAX_ARKZ_RESTORE_BYTES + 1).to_le_bytes()); // oversized flen
        manifest.extend_from_slice(&0u32.to_le_bytes()); // 0 chunks
        let m_sha = ark_sha256(&manifest);
        let mut blob = Vec::new();
        blob.extend_from_slice(&ARKZ_MAGIC);
        blob.extend_from_slice(&ARKZ_VERSION_V2.to_le_bytes());
        blob.extend_from_slice(&16u64.to_le_bytes()); // manifest_off = 16
        blob.extend_from_slice(&(manifest.len() as u32).to_le_bytes());
        blob.extend_from_slice(&m_sha);
        blob.extend_from_slice(&manifest);
        fs::write(&arc, &blob).expect("write bomb archive");
        let r = restore_arkz_v2(&arc, &dst);
        assert!(r.is_err(), "zip-bomb manifest must fail");
        assert!(!dst.join("save.ark").exists(), "must not create output file on rejected zip-bomb");

        // 3. Two-phase rollback leaves existing first file intact when second target is a directory.
        let src_dir = dir.join("src");
        let dst2 = dir.join("dst2");
        fs::create_dir_all(&src_dir).expect("mkdir src");
        fs::create_dir_all(&dst2).expect("mkdir dst2");
        fs::write(src_dir.join("a.ark"), b"NEW_DATA_A").expect("write a");
        fs::write(src_dir.join("b.ark"), b"NEW_DATA_B").expect("write b");
        let good_arc = dir.join("good.arkz");
        backup_ark_saves_pzr1(&src_dir, &good_arc).expect("backup");
        fs::write(dst2.join("a.ark"), b"ORIG_DATA_A").expect("write orig a");
        fs::create_dir_all(dst2.join("b.ark")).expect("block b with dir");
        let rb = restore_ark_saves_pzr1(&good_arc, &dst2);
        assert!(rb.is_err(), "expected failure when target b.ark is a directory");
        assert_eq!(
            fs::read(dst2.join("a.ark")).expect("read a after rollback"),
            b"ORIG_DATA_A",
            "two-phase rollback must preserve original a.ark"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pass2_arkz_v2_in_loop_zipbomb_and_wof_large_blocklist() {
        let dir = std::env::temp_dir().join(format!("ark_pass2_data_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");

        // 1. ARKZ v2 with expected_flen = 0 referencing a valid 16-byte chunk must fail in-loop before writing.
        let chunk_raw = vec![0x42u8; 16];
        let c_sha = ark_sha256(&chunk_raw);
        let mut blob = Vec::new();
        blob.extend_from_slice(&ARKZ_MAGIC);
        blob.extend_from_slice(&ARKZ_VERSION_V2.to_le_bytes());
        let hdr_placeholder_pos = blob.len();
        blob.extend_from_slice(&0u64.to_le_bytes()); // manifest_off placeholder
        blob.extend_from_slice(&0u32.to_le_bytes()); // manifest_len placeholder
        blob.extend_from_slice(&[0u8; 32]); // manifest_sha placeholder
        let chunk_off = blob.len() as u64;
        blob.push(0); // codec = raw
        blob.extend_from_slice(&(chunk_raw.len() as u32).to_le_bytes());
        blob.extend_from_slice(&(chunk_raw.len() as u32).to_le_bytes());
        blob.extend_from_slice(&c_sha);
        blob.extend_from_slice(&chunk_raw);
        let manifest_off = blob.len() as u64;
        let mut manifest = Vec::new();
        manifest.extend_from_slice(&1u32.to_le_bytes()); // file_count
        manifest.extend_from_slice(&1u32.to_le_bytes()); // unique_count
        manifest.extend_from_slice(&chunk_off.to_le_bytes());
        let rel = b"tiny.ark";
        manifest.extend_from_slice(&(rel.len() as u32).to_le_bytes());
        manifest.extend_from_slice(rel);
        manifest.extend_from_slice(&0u64.to_le_bytes()); // lied flen = 0
        manifest.extend_from_slice(&1u32.to_le_bytes()); // 1 chunk of 16 bytes
        manifest.extend_from_slice(&0u32.to_le_bytes());
        let m_sha = ark_sha256(&manifest);
        blob.extend_from_slice(&manifest);
        blob[hdr_placeholder_pos..hdr_placeholder_pos + 8].copy_from_slice(&manifest_off.to_le_bytes());
        blob[hdr_placeholder_pos + 8..hdr_placeholder_pos + 12].copy_from_slice(&(manifest.len() as u32).to_le_bytes());
        blob[hdr_placeholder_pos + 12..hdr_placeholder_pos + 44].copy_from_slice(&m_sha);
        let arc = dir.join("lied_flen.arkz");
        let out = dir.join("out");
        fs::write(&arc, &blob).expect("write");
        assert!(restore_arkz_v2(&arc, &out).is_err(), "in-loop flen overflow must fail");
        assert!(!out.join("tiny.ark").exists());

        // 2. WOF scanner skips >= 256 KiB .exe and .ark files before stratified entropy scan.
        let scan_dir = dir.join("wof_scan");
        fs::create_dir_all(&scan_dir).expect("mkdir scan");
        let zeros = vec![0u8; 300 * 1024];
        fs::write(scan_dir.join("game.exe"), &zeros).expect("write exe");
        fs::write(scan_dir.join("world.ark"), &zeros).expect("write ark");
        let rep = scan_ark_storage_entropy(&scan_dir, 64);
        assert_eq!(rep.lzx_files, 0, "blocked .exe/.ark must never be LZX candidates");
        assert_eq!(rep.xpress_files, 0, "blocked .exe/.ark must never be XPRESS candidates");
        assert_eq!(rep.skipped_files, 2);

        let _ = fs::remove_dir_all(&dir);
    }
}

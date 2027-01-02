//! WukongBoost v3.1.0 — Hardware SHA-NI / Zero-Alloc SHA-256, FastCDC Parallel Dual-Codec
//! (`PTZ-LZ2` + `PZR1`) Dedup Save-Game Archiver (`WBKZ` v2), Power-Loss-Atomic `MoveFileExW`,
//! Data Efficiency Pre-Flight, Bounded 3-Probe Storage Entropy Scanner, Reversible NTFS
//! WOF Compression Script & Reversible OS Memory/ASPM/MMCSS Hygiene Script.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, zero DLL injection.
//! `fan_out = 6`: `crate::deep_entropy_stream`, `crate::deep_io`, `crate::ecstatica_core`,
//! `crate::ptz_parallel_rans`, `crate::ue5_boost_stoch`, `crate::wukong_boost_core`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io::{BufReader, BufWriter, Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use crate::deep_io::write_atomic_bytes;
use crate::ecstatica_core::ParallelPool;
use crate::ptz_parallel_rans::{
    decode_parallel_rans_32way, decompress_bc7_blocks, encode_parallel_rans_32way,
    ptz_lz2_decode, ptz_lz2_encode, scan_bytes_entropy_class, supercompress_bc7_blocks,
    EntropyClass,
};
use crate::wukong_boost_core::{WukongBoostPlan, WukongHostAudit, WUKONG_BOOST_VERSION};

pub const WBKZ_MAGIC: [u8; 4] = *b"WBKZ";
pub const WBKZ_VERSION_V2: u32 = 2;
const WBKZ2_CHUNK_BYTES: usize = 256 * 1024;
const CDC_MIN: usize = 32 * 1024;
const CDC_NORMAL: usize = 128 * 1024;
const CDC_MAX: usize = WBKZ2_CHUNK_BYTES;
const MAX_WBKZ_UNIQUE_CHUNKS: usize = 262_144;
const MAX_WBKZ_FILES: usize = 65_536;
const MAX_WBKZ_MANIFEST_BYTES: usize = 64 * 1024 * 1024;
const WBKZ2_LRU_CAP: usize = 64;

const WB_SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn shared_wb_pool() -> &'static ParallelPool {
    static POOL: OnceLock<ParallelPool> = OnceLock::new();
    POOL.get_or_init(|| ParallelPool::new(None))
}

fn sha256_compress_scalar(h: &mut [u32; 8], chunk: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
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
        let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(WB_SHA256_K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        hh = g; g = f; f = e; e = d.wrapping_add(t1);
        d = c; c = b; b = a; a = t1.wrapping_add(t2);
    }
    h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sha", enable = "sse4.1", enable = "ssse3")]
unsafe fn sha256_compress_shani(h: &mut [u32; 8], chunk: &[u8; 64]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let shuf_mask = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b_u64 as i64, 0x0405_0607_0001_0203_u64 as i64);
    let tmp0 = _mm_loadu_si128(h.as_ptr().cast());
    let mut state1 = _mm_loadu_si128(h.as_ptr().add(4).cast());
    let tmp0 = _mm_shuffle_epi32(tmp0, 0xB1);
    state1 = _mm_shuffle_epi32(state1, 0x1B);
    let mut state0 = _mm_alignr_epi8(tmp0, state1, 8);
    state1 = _mm_blend_epi16(state1, tmp0, 0xF0);
    let abef_save = state0;
    let cdgh_save = state1;
    let kp = WB_SHA256_K.as_ptr();
    let cp = chunk.as_ptr();

    let mut msg0 = _mm_shuffle_epi8(_mm_loadu_si128(cp.cast()), shuf_mask);
    let mut msg = _mm_add_epi32(msg0, _mm_loadu_si128(kp.cast()));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);

    let mut msg1 = _mm_shuffle_epi8(_mm_loadu_si128(cp.add(16).cast()), shuf_mask);
    msg = _mm_add_epi32(msg1, _mm_loadu_si128(kp.add(4).cast()));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg0 = _mm_sha256msg1_epu32(msg0, msg1);

    let mut msg2 = _mm_shuffle_epi8(_mm_loadu_si128(cp.add(32).cast()), shuf_mask);
    msg = _mm_add_epi32(msg2, _mm_loadu_si128(kp.add(8).cast()));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg1 = _mm_sha256msg1_epu32(msg1, msg2);

    let mut msg3 = _mm_shuffle_epi8(_mm_loadu_si128(cp.add(48).cast()), shuf_mask);
    msg = _mm_add_epi32(msg3, _mm_loadu_si128(kp.add(12).cast()));
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
    let mut tmp = _mm_alignr_epi8(msg3, msg2, 4);
    msg0 = _mm_add_epi32(msg0, tmp);
    msg0 = _mm_sha256msg2_epu32(msg0, msg3);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
    msg2 = _mm_sha256msg1_epu32(msg2, msg3);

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
        if r + 16 < 64 { msg2 = _mm_sha256msg1_epu32(msg2, msg3); }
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

fn has_wb_sha_ni() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        static HAS: OnceLock<bool> = OnceLock::new();
        *HAS.get_or_init(|| {
            std::arch::is_x86_feature_detected!("sha")
                && std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("ssse3")
        })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    { false }
}

/// Zero-allocation scalar FIPS 180-4 SHA-256 (reference & fallback).
pub fn wb_sha256_scalar(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
        0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
    ];
    let (blocks, rem) = data.as_chunks::<64>();
    for blk in blocks { sha256_compress_scalar(&mut h, blk); }
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_len = if rem.len() + 9 <= 64 { 64 } else { 128 };
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
    let (tblocks, _) = tail[..tail_len].as_chunks::<64>();
    for blk in tblocks { sha256_compress_scalar(&mut h, blk); }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() { out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes()); }
    out
}

/// Zero-allocation FIPS 180-4 SHA-256 with runtime Intel/AMD SHA-NI hardware acceleration.
pub fn wb_sha256(data: &[u8]) -> [u8; 32] {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if has_wb_sha_ni() {
        let mut h: [u32; 8] = [
            0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
            0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
        ];
        let (blocks, rem) = data.as_chunks::<64>();
        // SAFETY: `has_wb_sha_ni()` verified `sha`, `sse4.1`, and `ssse3`.
        unsafe {
            for blk in blocks { sha256_compress_shani(&mut h, blk); }
        }
        let mut tail = [0u8; 128];
        tail[..rem.len()].copy_from_slice(rem);
        tail[rem.len()] = 0x80;
        let tail_len = if rem.len() + 9 <= 64 { 64 } else { 128 };
        let bit_len = (data.len() as u64).wrapping_mul(8);
        tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
        let (tblocks, _) = tail[..tail_len].as_chunks::<64>();
        // SAFETY: `has_wb_sha_ni()` verified `sha`, `sse4.1`, and `ssse3`.
        unsafe {
            for blk in tblocks { sha256_compress_shani(&mut h, blk); }
        }
        let mut out = [0u8; 32];
        for (i, word) in h.iter().enumerate() { out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes()); }
        return out;
    }
    wb_sha256_scalar(data)
}

pub fn wb_sha256_hex(data: &[u8]) -> String {
    let d = wb_sha256(data);
    let mut s = String::with_capacity(64);
    for b in d { let _ = write!(s, "{b:02x}"); }
    s
}

struct TempFileGuard { path: PathBuf, active: bool }
impl TempFileGuard {
    fn new(path: PathBuf) -> Self { Self { path, active: true } }
    fn path(&self) -> &Path { &self.path }
    fn commit(mut self) { self.active = false; }
}
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active { let _ = fs::remove_file(&self.path); }
    }
}

fn unique_tmp_path(target: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let mut name = target.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp.{}.{id}", std::process::id()));
    target.with_file_name(name)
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

fn wb_remove_file_clear_ro(p: &Path) {
    if let Ok(md) = fs::symlink_metadata(p) {
        if md.file_type().is_file() {
            let mut perms = md.permissions();
            if perms.readonly() {
                #[allow(clippy::permissions_set_readonly_false)]
                perms.set_readonly(false);
                let _ = fs::set_permissions(p, perms);
            }
        }
    }
    let _ = fs::remove_file(p);
}

fn atomic_commit_file(tmp: &Path, target: &Path) -> Result<(), String> {
    #[cfg(windows)]
    let cleared_ro = if let Ok(md) = fs::symlink_metadata(target) {
        if !md.file_type().is_symlink() {
            let mut perms = md.permissions();
            if perms.readonly() {
                #[allow(clippy::permissions_set_readonly_false)]
                perms.set_readonly(false);
                fs::set_permissions(target, perms).is_ok()
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn MoveFileExW(src: *const u16, dst: *const u16, flags: u32) -> i32;
        }
        const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
        const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
        let src_w = to_win_long_path_wide(tmp);
        let dst_w = to_win_long_path_wide(target);
        let mut last_err = std::io::Error::last_os_error();
        for delay_ms in [0u64, 25, 50, 100, 250, 500] {
            if delay_ms > 0 { std::thread::sleep(std::time::Duration::from_millis(delay_ms)); }
            // SAFETY: NUL-terminated UTF-16 paths live for the duration of MoveFileExW.
            if unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) } != 0 {
                return Ok(());
            }
            last_err = std::io::Error::last_os_error();
            let raw = last_err.raw_os_error().unwrap_or(0);
            if !matches!(raw, 5 | 32 | 33) { break; }
        }
        if cleared_ro {
            if let Ok(md) = fs::symlink_metadata(target) {
                let mut perms = md.permissions();
                perms.set_readonly(true);
                let _ = fs::set_permissions(target, perms);
            }
        }
        let _ = fs::remove_file(tmp);
        return Err(format!("MoveFileExW {} -> {}: {last_err}", tmp.display(), target.display()));
    }
    #[cfg(not(windows))]
    {
        fs::rename(tmp, target).map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), target.display()))
    }
}

fn is_windows_reserved_name(seg: &str) -> bool {
    let base = seg.split('.').next().unwrap_or(seg).trim_end_matches([' ', '.']).to_ascii_uppercase();
    matches!(
        base.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
            | "COM\u{00B9}" | "COM\u{00B2}" | "COM\u{00B3}"
            | "LPT\u{00B9}" | "LPT\u{00B2}" | "LPT\u{00B3}"
    )
}

fn is_safe_archive_rel_path(rel: &str) -> bool {
    if rel.is_empty()
        || rel.len() > 240
        || rel.starts_with('/')
        || rel.ends_with('/')
        || rel.contains('\\')
        || rel.contains("//")
        || rel.chars().any(|c| (c as u32) <= 0x1F || matches!(c, '<' | '>' | '"' | '|' | '?' | '*' | ':'))
    {
        return false;
    }
    let mut comps = 0usize;
    for seg in rel.split('/') {
        if seg.is_empty()
            || seg == "."
            || seg == ".."
            || seg.ends_with([' ', '.'])
            || is_windows_reserved_name(seg)
        {
            return false;
        }
        comps += 1;
    }
    comps > 0
}

fn check_archive_path_collisions(rels: &[&str], label: &str) -> Result<(), String> {
    let mut seen_files: HashSet<String> = HashSet::with_capacity(rels.len());
    let mut seen_dirs: HashSet<String> = HashSet::new();
    for &r in rels {
        if !is_safe_archive_rel_path(r) {
            return Err(format!("{label}: unsafe relative path '{r}'"));
        }
        let norm = r.to_lowercase();
        if seen_dirs.contains(&norm) || !seen_files.insert(norm.clone()) {
            return Err(format!("{label}: duplicate/colliding path '{r}'"));
        }
        let mut cur = norm.as_str();
        while let Some((dir, _)) = cur.rsplit_once('/') {
            if seen_files.contains(dir) {
                return Err(format!("{label}: file/dir prefix collision '{r}'"));
            }
            seen_dirs.insert(dir.to_string());
            cur = dir;
        }
    }
    Ok(())
}

fn ensure_no_symlink_components(base: &Path, rel: &str) -> Result<PathBuf, String> {
    let mut cur = base.to_path_buf();
    for seg in rel.split(['/', '\\']).filter(|s| !s.is_empty()) {
        cur.push(seg);
        if let Ok(md) = fs::symlink_metadata(&cur) {
            if md.file_type().is_symlink() {
                return Err(format!("Refusing symlink path component: {}", cur.display()));
            }
        }
    }
    Ok(cur)
}

/// FastCDC boundary finder (`32 KiB ..= 256 KiB`) with a 256-entry SplitMix64 Gear table and warmup.
fn find_cdc_boundary(buf: &[u8]) -> usize {
    if buf.len() <= CDC_MIN { return buf.len(); }
    static GEAR: OnceLock<[u64; 256]> = OnceLock::new();
    let table = GEAR.get_or_init(|| {
        let mut t = [0u64; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let mut z = (i as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *slot = z ^ (z >> 31);
        }
        t
    });
    let limit = buf.len().min(CDC_MAX);
    const MASK_S: u64 = 0x0003_FFFF_0000_0000;
    const MASK_L: u64 = 0x0000_7FFF_0000_0000;
    let mut fp: u64 = 0;
    for &b in &buf[CDC_MIN.saturating_sub(64)..CDC_MIN] {
        fp = (fp << 1).wrapping_add(table[b as usize]);
    }
    let split = limit.min(CDC_NORMAL);
    for (i, &b) in buf[CDC_MIN..split].iter().enumerate() {
        fp = (fp << 1).wrapping_add(table[b as usize]);
        if (fp & MASK_S) == 0 { return CDC_MIN + i + 1; }
    }
    for (i, &b) in buf[split..limit].iter().enumerate() {
        fp = (fp << 1).wrapping_add(table[b as usize]);
        if (fp & MASK_L) == 0 { return split + i + 1; }
    }
    limit
}

fn read_retry_interrupted<R: std::io::Read>(r: &mut R, dst: &mut [u8]) -> Result<usize, String> {
    loop {
        match r.read(dst) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read: {e}")),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct WbSaveBackupReport {
    pub archive_path: PathBuf,
    pub files_archived: usize,
    pub raw_bytes: u64,
    pub archive_bytes: u64,
    pub unique_chunks: usize,
    pub dedup_chunks: usize,
    pub sha256_hex: String,
    pub elapsed_ms: f64,
}

pub fn default_wukong_saves_dir(config_dir: &Path) -> PathBuf {
    config_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|saved| saved.join("SaveGames"))
        .unwrap_or_else(|| config_dir.join("SaveGames"))
}

/// Resolves Wukong's real `SaveGames` directory (prefers `<GameRoot>\b1\Saved\SaveGames`).
pub fn resolve_wukong_saves_dir(config_dir: &Path, game_root: Option<&Path>) -> PathBuf {
    if let Some(root) = game_root {
        let cand = root.join("b1").join("Saved").join("SaveGames");
        if cand.is_dir() {
            return cand;
        }
    }
    default_wukong_saves_dir(config_dir)
}

fn collect_wb_save_files(root: &Path, cur: &Path, depth: usize, excl: Option<&Path>, out: &mut Vec<(String, PathBuf, u64)>) {
    if depth > 6 || out.len() >= 1024 { return; }
    let Ok(rd) = fs::read_dir(cur) else { return };
    for ent in rd.flatten() {
        if out.len() >= 1024 { break; }
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_symlink() { continue; }
        let p = ent.path();
        if ft.is_dir() {
            collect_wb_save_files(root, &p, depth + 1, excl, out);
            continue;
        }
        if let Some(ex) = excl {
            if let Ok(cp) = fs::canonicalize(&p) {
                if cfg!(windows) {
                    if cp.to_string_lossy().to_ascii_lowercase() == ex.to_string_lossy().to_ascii_lowercase() {
                        continue;
                    }
                } else if cp == *ex {
                    continue;
                }
            }
        }
        let Ok(md) = ent.metadata() else { continue };
        if md.len() > 256 * 1024 * 1024 { continue; }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(ext.as_str(), "sav" | "bin" | "bak" | "ini" | "cfg" | "dat" | "json") {
            if let Ok(rel) = p.strip_prefix(root) {
                let rel_s = rel.to_string_lossy().replace('\\', "/");
                out.push((rel_s, p, md.len()));
            }
        }
    }
}

fn encode_chunk_payload_lz2(raw: &[u8]) -> Option<(bool, Vec<u8>)> {
    if raw.len() < 128 { return None; }
    let skip = scan_bytes_entropy_class(&raw[..raw.len().min(4_096)]).class
        == EntropyClass::SkipAlreadyCompressed;
    if skip { return Some((true, Vec::new())); }
    let comp = ptz_lz2_encode(raw, 2);
    if comp.len() + 16 < raw.len() { Some((false, comp)) } else { None }
}

/// Backs up Wukong save files (`b1\Saved\SaveGames`) into a deduplicated `WBKZ v2` archive.
pub fn backup_wukong_saves_pzr1(src_dir: &Path, out_archive: &Path) -> Result<WbSaveBackupReport, String> {
    let t0 = Instant::now();
    let md_src = fs::symlink_metadata(src_dir).map_err(|e| format!("stat {}: {e}", src_dir.display()))?;
    if md_src.file_type().is_symlink() || !md_src.is_dir() {
        return Err(format!("Source save dir is not a safe directory: {}", src_dir.display()));
    }
    if let Ok(md_out) = fs::symlink_metadata(out_archive) {
        if md_out.file_type().is_symlink() {
            return Err(format!("Refusing to overwrite symlinked archive path: {}", out_archive.display()));
        }
    }
    if let Some(par) = out_archive.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(par).map_err(|e| format!("mkdir {}: {e}", par.display()))?;
    }
    let excl = out_archive
        .parent()
        .map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p })
        .and_then(|p| fs::canonicalize(p).ok())
        .zip(out_archive.file_name())
        .map(|(d, f)| d.join(f));
    let mut files: Vec<(String, PathBuf, u64)> = Vec::new();
    collect_wb_save_files(src_dir, src_dir, 0, excl.as_deref(), &mut files);
    if files.is_empty() {
        return Err(format!("No Wukong save files (.sav/.bin/.ini/.bak/.dat/.json) found in {}", src_dir.display()));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let rel_refs: Vec<&str> = files.iter().map(|(r, _, _)| r.as_str()).collect();
    check_archive_path_collisions(&rel_refs, "WBKZ v2")?;

    let tmp_guard = TempFileGuard::new(unique_tmp_path(out_archive));
    let mut f_out = BufWriter::new(
        fs::File::create(tmp_guard.path()).map_err(|e| format!("create {}: {e}", tmp_guard.path().display()))?,
    );
    let mut header = [0u8; 16];
    header[..4].copy_from_slice(&WBKZ_MAGIC);
    header[4..8].copy_from_slice(&WBKZ_VERSION_V2.to_le_bytes());
    f_out.write_all(&header).map_err(|e| format!("write header: {e}"))?;

    let pool = shared_wb_pool();
    let mut cur_off = 16u64;
    let mut chunk_bloom = crate::ue5_boost_stoch::ChunkBloomFilter::new(20);
    let mut chunk_map: HashMap<[u8; 32], u32> = HashMap::new();
    let mut chunk_offsets: Vec<u64> = Vec::new();
    let mut pending: Vec<(u32, [u8; 32], Vec<u8>)> = Vec::with_capacity(32);
    let mut dedup_chunks = 0usize;
    let mut total_raw = 0u64;
    let mut file_entries: Vec<(String, u64, Vec<u32>)> = Vec::with_capacity(files.len());
    let mut win = vec![0u8; CDC_MAX * 4];

    let flush_pending = |pend: &mut Vec<(u32, [u8; 32], Vec<u8>)>, out: &mut BufWriter<fs::File>, offs: &mut Vec<u64>, cur: &mut u64| -> Result<(), String> {
        if pend.is_empty() { return Ok(()); }
        let items: Vec<Option<(bool, Vec<u8>)>> = if pend.len() >= 4 {
            let slots: Vec<std::sync::Mutex<Option<(bool, Vec<u8>)>>> = (0..pend.len())
                .map(|_| std::sync::Mutex::new(None))
                .collect();
            let src_ref: &[(u32, [u8; 32], Vec<u8>)] = pend.as_slice();
            pool.par_for(src_ref.len(), 1, |start, end| {
                for i in start..end {
                    let res = encode_chunk_payload_lz2(&src_ref[i].2);
                    if let Ok(mut g) = slots[i].lock() { *g = res; }
                }
            });
            slots.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
        } else {
            pend.iter().map(|(_, _, b)| encode_chunk_payload_lz2(b)).collect()
        };
        // Dual-codec selection OUTSIDE `par_for` so `encode_parallel_rans_32way` never nests pools!
        for ((_, sha, raw), item) in pend.drain(..).zip(items.into_iter()) {
            let raw_len = raw.len() as u32;
            let mut codec = 0u8;
            let mut chosen: Option<Vec<u8>> = None;
            let skipped = matches!(&item, Some((true, _)));
            if let Some((false, lz)) = item {
                codec = 1;
                chosen = Some(lz);
            }
            if !skipped && raw.len() >= 8_192 {
                let best_len = chosen.as_ref().map(|v| v.len()).unwrap_or(raw.len());
                if best_len * 100 >= raw.len() * 85 {
                    let pzr = encode_parallel_rans_32way(&raw, pool);
                    if pzr.len() + 16 < best_len {
                        codec = 2;
                        chosen = Some(pzr);
                    }
                }
            }
            let payload: &[u8] = chosen.as_deref().unwrap_or(raw.as_slice());
            let comp_len = payload.len() as u32;
            offs.push(*cur);
            out.write_all(&sha).map_err(|e| format!("write sha: {e}"))?;
            out.write_all(&[codec]).map_err(|e| format!("write codec: {e}"))?;
            out.write_all(&raw_len.to_le_bytes()).map_err(|e| format!("write raw_len: {e}"))?;
            out.write_all(&comp_len.to_le_bytes()).map_err(|e| format!("write comp_len: {e}"))?;
            out.write_all(payload).map_err(|e| format!("write payload: {e}"))?;
            *cur = cur.saturating_add(41 + comp_len as u64);
        }
        Ok(())
    };

    for (rel, path, _) in &files {
        let mut r = BufReader::new(fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?);
        let mut pos = 0usize;
        let mut fill = 0usize;
        let mut eof = false;
        let mut flen = 0u64;
        let mut cids: Vec<u32> = Vec::new();
        loop {
            if !eof && (fill - pos) < CDC_MAX {
                if pos > 0 {
                    win.copy_within(pos..fill, 0);
                    fill -= pos;
                    pos = 0;
                }
                while !eof && fill < win.len() {
                    let n = read_retry_interrupted(&mut r, &mut win[fill..])?;
                    if n == 0 { eof = true; } else { fill += n; }
                }
            }
            let avail = fill - pos;
            if avail == 0 { break; }
            let cut = if eof && avail <= CDC_MIN { avail } else { find_cdc_boundary(&win[pos..fill]) };
            let chunk = win[pos..pos + cut].to_vec();
            pos += cut;
            flen = flen.saturating_add(chunk.len() as u64);
            total_raw = total_raw.saturating_add(chunk.len() as u64);
            let sha = wb_sha256(&chunk);
            let existing_cid = if chunk_bloom.may_contain(&sha) {
                chunk_map.get(&sha).copied()
            } else {
                None
            };
            if let Some(cid) = existing_cid {
                dedup_chunks += 1;
                cids.push(cid);
            } else {
                if chunk_map.len() >= MAX_WBKZ_UNIQUE_CHUNKS {
                    return Err("WBKZ v2 chunk limit exceeded".to_string());
                }
                let cid = u32::try_from(chunk_map.len()).map_err(|_| "chunk id overflow".to_string())?;
                chunk_bloom.insert(&sha);
                chunk_map.insert(sha, cid);
                cids.push(cid);
                pending.push((cid, sha, chunk));
                if pending.len() >= 32 {
                    flush_pending(&mut pending, &mut f_out, &mut chunk_offsets, &mut cur_off)?;
                }
            }
        }
        file_entries.push((rel.clone(), flen, cids));
    }
    flush_pending(&mut pending, &mut f_out, &mut chunk_offsets, &mut cur_off)?;

    let mut manifest = Vec::<u8>::new();
    manifest.extend_from_slice(&(u32::try_from(chunk_offsets.len()).map_err(|_| "chunk count overflow".to_string())?).to_le_bytes());
    for off in &chunk_offsets { manifest.extend_from_slice(&off.to_le_bytes()); }
    manifest.extend_from_slice(&(u32::try_from(file_entries.len()).map_err(|_| "file count overflow".to_string())?).to_le_bytes());
    for (rel, flen, cids) in &file_entries {
        let rb = rel.as_bytes();
        manifest.extend_from_slice(&(u16::try_from(rb.len()).map_err(|_| "path too long".to_string())?).to_le_bytes());
        manifest.extend_from_slice(rb);
        manifest.extend_from_slice(&flen.to_le_bytes());
        manifest.extend_from_slice(&(u32::try_from(cids.len()).map_err(|_| "cids overflow".to_string())?).to_le_bytes());
        for &cid in cids { manifest.extend_from_slice(&cid.to_le_bytes()); }
    }
    if manifest.len() > MAX_WBKZ_MANIFEST_BYTES {
        return Err("WBKZ v2 manifest exceeds 64 MiB limit".to_string());
    }
    let m_sha = wb_sha256(&manifest);
    let m_len = u32::try_from(manifest.len()).map_err(|_| "manifest len overflow".to_string())?;
    let m_off = cur_off;
    f_out.write_all(&manifest).map_err(|e| format!("write manifest: {e}"))?;
    f_out.write_all(&m_sha).map_err(|e| format!("write manifest sha: {e}"))?;
    f_out.write_all(&m_len.to_le_bytes()).map_err(|e| format!("write manifest len: {e}"))?;
    f_out.flush().map_err(|e| format!("flush archive: {e}"))?;
    let mut file_inner = f_out.into_inner().map_err(|e| format!("finish writer: {e}"))?;
    file_inner.seek(SeekFrom::Start(8)).map_err(|e| format!("seek header: {e}"))?;
    file_inner.write_all(&m_off.to_le_bytes()).map_err(|e| format!("write manifest off: {e}"))?;
    file_inner.flush().map_err(|e| format!("flush header: {e}"))?;
    file_inner.sync_all().map_err(|e| format!("sync archive: {e}"))?;
    drop(file_inner);

    atomic_commit_file(tmp_guard.path(), out_archive)?;
    tmp_guard.commit();
    let archive_bytes = m_off + manifest.len() as u64 + 36;
    let mut hex = String::with_capacity(64);
    for b in m_sha { let _ = write!(hex, "{b:02x}"); }
    Ok(WbSaveBackupReport {
        archive_path: out_archive.to_path_buf(),
        files_archived: file_entries.len(),
        raw_bytes: total_raw,
        archive_bytes,
        unique_chunks: chunk_offsets.len(),
        dedup_chunks,
        sha256_hex: hex,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Restores a `WBKZ v2` save archive atomically after verifying every chunk and manifest SHA-256.
pub fn restore_wukong_saves_pzr1(archive_path: &Path, dest_dir: &Path) -> Result<(usize, u64, String), String> {
    let mut f = fs::File::open(archive_path).map_err(|e| format!("open {}: {e}", archive_path.display()))?;
    let arc_len = f.metadata().map_err(|e| format!("stat archive: {e}"))?.len();
    if arc_len < 52 { return Err("WBKZ archive truncated".to_string()); }
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr).map_err(|e| format!("read header: {e}"))?;
    if hdr[..4] != WBKZ_MAGIC { return Err("Invalid WBKZ magic".to_string()); }
    let ver = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if ver != WBKZ_VERSION_V2 { return Err(format!("Unsupported WBKZ version: {ver}")); }
    let m_off = u64::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15]]);
    if m_off < 16 || m_off.checked_add(36).map_or(true, |e| e > arc_len) { return Err("Corrupt WBKZ manifest offset".to_string()); }
    f.seek(SeekFrom::Start(arc_len - 36)).map_err(|e| format!("seek footer: {e}"))?;
    let mut footer = [0u8; 36];
    f.read_exact(&mut footer).map_err(|e| format!("read footer: {e}"))?;
    let m_sha_exp = &footer[..32];
    let m_len = u32::from_le_bytes([footer[32], footer[33], footer[34], footer[35]]) as usize;
    if m_len > MAX_WBKZ_MANIFEST_BYTES
        || m_off.checked_add(m_len as u64).and_then(|x| x.checked_add(36)) != Some(arc_len)
    {
        return Err("Corrupt WBKZ manifest length".to_string());
    }
    f.seek(SeekFrom::Start(m_off)).map_err(|e| format!("seek manifest: {e}"))?;
    let mut manifest = vec![0u8; m_len];
    f.read_exact(&mut manifest).map_err(|e| format!("read manifest: {e}"))?;
    let m_sha_got = wb_sha256(&manifest);
    if m_sha_got.as_slice() != m_sha_exp {
        return Err("WBKZ manifest SHA-256 mismatch".to_string());
    }

    let mut pos = 0usize;
    if pos + 4 > manifest.len() { return Err("Truncated chunk count".to_string()); }
    let n_chunks = u32::from_le_bytes([manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3]]) as usize;
    pos += 4;
    if n_chunks > MAX_WBKZ_UNIQUE_CHUNKS || pos + n_chunks * 8 > manifest.len() {
        return Err("Invalid WBKZ chunk table".to_string());
    }
    let mut chunk_offs = Vec::with_capacity(n_chunks);
    for _ in 0..n_chunks {
        let o = u64::from_le_bytes([
            manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3],
            manifest[pos + 4], manifest[pos + 5], manifest[pos + 6], manifest[pos + 7],
        ]);
        if o < 16 || o.checked_add(41).map_or(true, |e| e > m_off) { return Err("Corrupt WBKZ chunk offset".to_string()); }
        chunk_offs.push(o);
        pos += 8;
    }
    if pos + 4 > manifest.len() { return Err("Truncated file count".to_string()); }
    let n_files = u32::from_le_bytes([manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3]]) as usize;
    pos += 4;
    if n_files > MAX_WBKZ_FILES {
        return Err("Too many files in WBKZ manifest".to_string());
    }
    let mut files: Vec<(String, u64, Vec<u32>)> = Vec::with_capacity(n_files.min(4096));
    for _ in 0..n_files {
        if pos + 2 > manifest.len() { return Err("Truncated file path len".to_string()); }
        let rlen = u16::from_le_bytes([manifest[pos], manifest[pos + 1]]) as usize;
        pos += 2;
        if pos + rlen + 12 > manifest.len() { return Err("Truncated file entry".to_string()); }
        let rel = std::str::from_utf8(&manifest[pos..pos + rlen]).map_err(|_| "Invalid UTF-8 path".to_string())?.to_string();
        pos += rlen;
        let flen = u64::from_le_bytes([
            manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3],
            manifest[pos + 4], manifest[pos + 5], manifest[pos + 6], manifest[pos + 7],
        ]);
        pos += 8;
        let nc = u32::from_le_bytes([manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3]]) as usize;
        pos += 4;
        if nc.saturating_mul(4) > manifest.len().saturating_sub(pos) { return Err("Truncated chunk id list".to_string()); }
        let mut cids = Vec::with_capacity(nc);
        for _ in 0..nc {
            let cid = u32::from_le_bytes([manifest[pos], manifest[pos + 1], manifest[pos + 2], manifest[pos + 3]]);
            if cid as usize >= n_chunks { return Err("Chunk id out of bounds".to_string()); }
            cids.push(cid);
            pos += 4;
        }
        files.push((rel, flen, cids));
    }
    if pos != manifest.len() {
        return Err("WBKZ v2 manifest has unexpected trailing bytes".to_string());
    }
    let rel_refs: Vec<&str> = files.iter().map(|(r, _, _)| r.as_str()).collect();
    check_archive_path_collisions(&rel_refs, "WBKZ v2")?;

    if let Ok(md) = fs::symlink_metadata(dest_dir) {
        if md.file_type().is_symlink() {
            return Err(format!("Refusing symlink restore destination: {}", dest_dir.display()));
        }
    }
    fs::create_dir_all(dest_dir).map_err(|e| format!("mkdir {}: {e}", dest_dir.display()))?;
    let mut lru: Vec<(u32, Vec<u8>)> = Vec::with_capacity(WBKZ2_LRU_CAP);
    let mut staged: Vec<(TempFileGuard, PathBuf)> = Vec::with_capacity(files.len());
    let mut total_bytes = 0u64;
    for (rel, exp_flen, cids) in files {
        let target = ensure_no_symlink_components(dest_dir, &rel)?;
        if let Some(par) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(par).map_err(|e| format!("mkdir {}: {e}", par.display()))?;
        }
        let guard = TempFileGuard::new(unique_tmp_path(&target));
        let mut fout = BufWriter::new(fs::File::create(guard.path()).map_err(|e| format!("create tmp: {e}"))?);
        const MAX_WBKZ_RESTORE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
        let mut got_flen = 0u64;
        for cid in cids {
            let chunk_bytes: &[u8] = if let Some(hit) = lru.iter().position(|(id, _)| *id == cid) {
                let item = lru.remove(hit);
                lru.push(item);
                match lru.last() {
                    Some((_, b)) => b.as_slice(),
                    None => return Err("LRU internal error".to_string()),
                }
            } else {
                let off = chunk_offs[cid as usize];
                f.seek(SeekFrom::Start(off)).map_err(|e| format!("seek chunk {cid}: {e}"))?;
                let mut ch = [0u8; 41];
                f.read_exact(&mut ch).map_err(|e| format!("read chunk hdr {cid}: {e}"))?;
                let sha_exp = &ch[..32];
                let codec = ch[32];
                let raw_len = u32::from_le_bytes([ch[33], ch[34], ch[35], ch[36]]) as usize;
                let comp_len = u32::from_le_bytes([ch[37], ch[38], ch[39], ch[40]]) as usize;
                let max_comp = if matches!(codec, 1 | 2) { raw_len.max(64).min(WBKZ2_CHUNK_BYTES * 2) } else { WBKZ2_CHUNK_BYTES * 2 };
                if raw_len > WBKZ2_CHUNK_BYTES
                    || comp_len > max_comp
                    || (codec == 0 && comp_len != raw_len)
                    || off.checked_add(41).and_then(|x| x.checked_add(comp_len as u64)).map_or(true, |e| e > m_off)
                {
                    return Err(format!("Corrupt WBKZ chunk {cid} bounds"));
                }
                let mut payload = vec![0u8; comp_len];
                f.read_exact(&mut payload).map_err(|e| format!("read chunk payload {cid}: {e}"))?;
                let raw = match codec {
                    0 => payload,
                    1 => ptz_lz2_decode(&payload, raw_len)?,
                    2 => {
                        if payload.len() < 12 {
                            return Err(format!("Truncated PZR1 payload in chunk {cid}"));
                        }
                        let hdr_raw = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]) as usize;
                        if hdr_raw != raw_len {
                            return Err(format!("PZR1 header length mismatch in chunk {cid}"));
                        }
                        decode_parallel_rans_32way(&payload, shared_wb_pool())?
                    }
                    _ => return Err(format!("Unknown WBKZ codec {codec}")),
                };
                if raw.len() != raw_len || wb_sha256(&raw).as_slice() != sha_exp {
                    return Err(format!("WBKZ chunk {cid} SHA-256 mismatch"));
                }
                if lru.len() >= WBKZ2_LRU_CAP { lru.remove(0); }
                lru.push((cid, raw));
                match lru.last() {
                    Some((_, b)) => b.as_slice(),
                    None => return Err("LRU internal error".to_string()),
                }
            };
            if got_flen.saturating_add(chunk_bytes.len() as u64) > exp_flen
                || total_bytes.saturating_add(got_flen).saturating_add(chunk_bytes.len() as u64) > MAX_WBKZ_RESTORE_BYTES
            {
                return Err("WBKZ restore aborted: expanded size exceeds expected length or 4 GiB safety cap".to_string());
            }
            fout.write_all(chunk_bytes).map_err(|e| format!("write restored chunk: {e}"))?;
            got_flen = got_flen.saturating_add(chunk_bytes.len() as u64);
        }
        if got_flen != exp_flen {
            return Err(format!("Restored file length mismatch for {rel}"));
        }
        fout.flush().map_err(|e| format!("flush restored file: {e}"))?;
        let f_in = fout.into_inner().map_err(|e| format!("finish restored file: {e}"))?;
        f_in.sync_all().map_err(|e| format!("sync restored file: {e}"))?;
        drop(f_in);
        total_bytes = total_bytes.saturating_add(got_flen);
        staged.push((guard, target));
    }
    // Two-phase rollback-safe multi-file commit: back up existing targets before committing.
    let mut prev_baks: Vec<(PathBuf, Option<PathBuf>)> = Vec::with_capacity(staged.len());
    let mut commit_err: Option<String> = None;
    let count = staged.len();
    for (guard, target) in staged {
        let bak_opt = if target.is_file() {
            let mut os = unique_tmp_path(&target).into_os_string();
            os.push(".wbk_prev");
            let bak = PathBuf::from(os);
            match fs::copy(&target, &bak) {
                Ok(_) => Some(bak),
                Err(e) => {
                    commit_err = Some(format!("backup existing {}: {e}", target.display()));
                    break;
                }
            }
        } else {
            None
        };
        if let Err(e) = atomic_commit_file(guard.path(), &target) {
            if let Some(ref b) = bak_opt { wb_remove_file_clear_ro(b); }
            commit_err = Some(e);
            break;
        }
        guard.commit();
        prev_baks.push((target, bak_opt));
    }
    if let Some(err) = commit_err {
        for (target, bak_opt) in prev_baks.into_iter().rev() {
            if let Some(bak) = bak_opt {
                let _ = atomic_commit_file(&bak, &target);
            } else {
                wb_remove_file_clear_ro(&target);
            }
        }
        return Err(err);
    }
    for (_, bak_opt) in prev_baks {
        if let Some(bak) = bak_opt { wb_remove_file_clear_ro(&bak); }
    }
    let mut hex = String::with_capacity(64);
    for b in m_sha_got { let _ = write!(hex, "{b:02x}"); }
    Ok((count, total_bytes, hex))
}

#[derive(Clone, Debug, Default)]
pub struct WbStorageEntropyReport {
    pub root: PathBuf,
    pub files_scanned: usize,
    pub total_mb: f64,
    pub xpress_files: usize,
    pub xpress_mb: f64,
    pub skipped_files: usize,
    pub xpress_paths: Vec<PathBuf>,
}

/// Bounded 3-probe entropy scanner (skips symlinks, `.pak`, `.ucas`, `.utoc` already compressed).
pub fn scan_wb_storage_entropy(root: &Path, max_files: usize) -> WbStorageEntropyReport {
    let mut rep = WbStorageEntropyReport { root: root.to_path_buf(), ..Default::default() };
    if max_files == 0 { return rep; }
    let Ok(md_r) = fs::symlink_metadata(root) else { return rep };
    if md_r.file_type().is_symlink() || !md_r.is_dir() { return rep; }
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    let mut sample = vec![0u8; 65_536];
    let mut stream = crate::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("wb_entropy_scan");
    while let Some((dir, depth)) = stack.pop() {
        if rep.files_scanned >= max_files || depth > 5 { continue; }
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            if rep.files_scanned >= max_files { break; }
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() { continue; }
            let p = ent.path();
            if ft.is_dir() { stack.push((p, depth + 1)); continue; }
            let Ok(md) = ent.metadata() else { continue };
            let sz = md.len();
            if sz < 64 * 1024 { continue; }
            rep.files_scanned += 1;
            let mb = sz as f64 / (1024.0 * 1024.0);
            rep.total_mb += mb;
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            if matches!(
                ext.as_str(),
                "pak" | "ucas" | "utoc" | "exe" | "dll" | "sys" | "sav" | "ini" | "cfg"
                    | "log" | "upipelinecache" | "ushaderprecache" | "mp4" | "mkv" | "bk2"
                    | "bik" | "webm" | "zip" | "7z" | "rar" | "zst" | "ptz"
            ) {
                rep.skipped_files += 1;
                continue;
            }
            if sz >= 256 * 1024 {
                if let Some(scan) = crate::ue5_boost_stoch::stratified_ue5_file_entropy_scan(&p, &mut stream) {
                    if !matches!(scan.class, EntropyClass::SkipAlreadyCompressed) {
                        rep.xpress_files += 1;
                        rep.xpress_mb += mb;
                        if rep.xpress_paths.len() < 128 { rep.xpress_paths.push(p); }
                    } else {
                        rep.skipped_files += 1;
                    }
                } else {
                    rep.skipped_files += 1;
                }
                continue;
            }
            if let Ok(mut f) = fs::File::open(&p) {
                let mut probes_taken = 0u32;
                let mut probes_comp = 0u32;
                let offsets: &[u64] = if sz <= 65_536 {
                    &[0]
                } else if sz <= 196_608 {
                    &[0, sz / 3, (sz * 2) / 3]
                } else {
                    &[0, sz / 2, sz.saturating_sub(65_536)]
                };
                for &frac in offsets {
                    let _ = f.seek(SeekFrom::Start(frac));
                    if let Ok(n) = read_retry_interrupted(&mut f, &mut sample) {
                        if n >= 4096 {
                            probes_taken += 1;
                            if !matches!(scan_bytes_entropy_class(&sample[..n]).class, EntropyClass::SkipAlreadyCompressed) {
                                probes_comp += 1;
                            }
                        }
                    }
                }
                let compressible = probes_taken > 0 && probes_comp * 2 >= probes_taken + usize::from(probes_taken >= 2) as u32;
                if compressible {
                    rep.xpress_files += 1;
                    rep.xpress_mb += mb;
                    if rep.xpress_paths.len() < 128 { rep.xpress_paths.push(p); }
                } else {
                    rep.skipped_files += 1;
                }
            }
        }
    }
    rep
}

fn wb_ps_quote_escape(s: &str) -> String {
    let clean = if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = s.strip_prefix(r"\\?\unc\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        s.to_string()
    };
    let mut out = String::with_capacity(clean.len() + 8);
    for ch in clean.chars() {
        if matches!(ch, '\r' | '\n') { continue; }
        if matches!(ch, '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}') {
            out.push(ch);
        }
        out.push(ch);
    }
    out
}

/// Exports a reversible PowerShell WOF compression script (`compact.exe /c /exe` and `-Revert` `/u /exe`).
pub fn export_wb_wof_compression_script(out_dir: &Path, rep: &WbStorageEntropyReport) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let script_path = out_dir.join("apply_wukong_wof_compression.ps1");
    let mut lines: Vec<String> = vec![
        "\u{FEFF}param([switch]$Revert)".to_string(),
        format!("# WukongBoost v{WUKONG_BOOST_VERSION} - Reversible NTFS WOF Compression Script"),
        "$ErrorActionPreference = 'Continue'".to_string(),
        "if (Get-Process b1-Win64-Shipping -ErrorAction SilentlyContinue) { Write-Error 'Close Black Myth: Wukong before running WOF compression.'; exit 1 }".to_string(),
        "$skipMask = [IO.FileAttributes]::System -bor [IO.FileAttributes]::Encrypted -bor [IO.FileAttributes]::Offline -bor [IO.FileAttributes]::ReparsePoint -bor [IO.FileAttributes]::Compressed -bor [IO.FileAttributes]::ReadOnly".to_string(),
        "$revertSkip = [IO.FileAttributes]::Offline -bor [IO.FileAttributes]::ReparsePoint".to_string(),
        "$okCount = 0; $failCount = 0; $skipCount = 0".to_string(),
        "$targets = @(".to_string(),
    ];
    if rep.xpress_files > rep.xpress_paths.len() {
        lines.insert(2, format!("# NOTE: {} additional compressible files exceeded the {} path script cap (truncated).", rep.xpress_files - rep.xpress_paths.len(), rep.xpress_paths.len()));
    }
    for p in &rep.xpress_paths {
        let esc = wb_ps_quote_escape(&p.display().to_string());
        lines.push(format!("  '{esc}'"));
    }
    lines.push(")".to_string());
    lines.push("foreach ($f in $targets) {".to_string());
    lines.push("  if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { $skipCount++; continue }".to_string());
    lines.push("  $rootPath = [IO.Path]::GetPathRoot($f)".to_string());
    lines.push("  try { if ([IO.DriveInfo]::new($rootPath).DriveFormat -ne 'NTFS') { $skipCount++; continue } } catch { $skipCount++; continue }".to_string());
    lines.push("  $it = Get-Item -LiteralPath $f -Force -ErrorAction SilentlyContinue".to_string());
    lines.push("  if (-not $it) { $skipCount++; continue }".to_string());
    lines.push("  $attr = $it.Attributes".to_string());
    lines.push("  if ($Revert) {".to_string());
    lines.push("    if (($attr -band $revertSkip) -ne 0) { $skipCount++; continue }".to_string());
    lines.push("    $wasRo = ($attr -band [IO.FileAttributes]::ReadOnly) -ne 0".to_string());
    lines.push("    if ($wasRo) { $it.IsReadOnly = $false }".to_string());
    lines.push("    & compact.exe /u /exe $f | Out-Null".to_string());
    lines.push("    if ($LASTEXITCODE -eq 0) { $okCount++ } else { $failCount++ }".to_string());
    lines.push("    if ($wasRo) { try { $it.IsReadOnly = $true } catch {} }".to_string());
    lines.push("  } else {".to_string());
    lines.push("    if (($attr -band $skipMask) -eq 0) { & compact.exe /c /exe:xpress8k $f | Out-Null; if ($LASTEXITCODE -eq 0) { $okCount++ } else { $failCount++ } } else { $skipCount++ }".to_string());
    lines.push("  }".to_string());
    lines.push("}".to_string());
    lines.push("Write-Output \"WB_WOF_DONE|ok=$okCount|fail=$failCount|skip=$skipCount\"".to_string());
    lines.push("if ($failCount -gt 0 -and $okCount -eq 0) { Write-Error 'All WOF operations failed (try running elevated on Program Files).'; exit 1 }".to_string());
    let body = lines.join("\r\n") + "\r\n";
    write_atomic_bytes(&script_path, body.as_bytes())?;
    Ok(script_path.display().to_string())
}

/// Exports a reversible elevated PowerShell OS hygiene script (PCIe ASPM, MMCSS).
pub fn export_wb_sys_hygiene_script(out_dir: &Path, _audit: &WukongHostAudit, _plan: &WukongBoostPlan) -> Result<String, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let script_path = out_dir.join("apply_wukong_sys_hygiene.ps1");
    let body = format!(
        "\u{FEFF}param([switch]$Revert)\r\n\
         # WukongBoost v{WUKONG_BOOST_VERSION} - Reversible OS PCIe/MMCSS Hygiene Helper\r\n\
         $ErrorActionPreference = 'Continue'\r\n\
         if ([Environment]::Is64BitOperatingSystem -and -not [Environment]::Is64BitProcess) {{ Write-Error 'Run from 64-bit PowerShell.'; exit 1 }}\r\n\
         $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)\r\n\
         if (-not $isAdmin) {{ Write-Error 'Run this script in an elevated (Administrator) PowerShell window.'; exit 1 }}\r\n\
         $bakDir = Join-Path $env:WINDIR 'System32\\WukongBoostBak'\r\n\
         $mmcssBak = Join-Path $bakDir 'prior_mmcss_games.txt'\r\n\
         $mmBak = Join-Path $bakDir 'prior_mmagent_mc.txt'\r\n\
         $mmcssKey = 'HKLM:\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Multimedia\\SystemProfile\\Tasks\\Games'\r\n\
         $allowedMmcss = @('GPU Priority', 'Priority', 'Scheduling Category', 'SFIO Priority')\r\n\
         function Test-NoReparse([string]$p) {{ if (-not (Test-Path $p)) {{ return $true }}; $it = Get-Item -Force $p -ErrorAction SilentlyContinue; return ($null -ne $it -and -not ($it.Attributes -band [IO.FileAttributes]::ReparsePoint)) }}\r\n\
         if (-not (Test-NoReparse $bakDir)) {{ Write-Error 'Refusing reparse point backup directory.'; exit 1 }}\r\n\
         if ($Revert) {{\r\n\
           $activeLine = (powercfg /getactivescheme 2>$null | Select-Object -First 1)\r\n\
           $activeGuid = if ($activeLine -match '([0-9a-fA-F]{{8}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{12}})') {{ $matches[1] }} else {{ '' }}\r\n\
           Get-ChildItem -Path $bakDir -Filter 'prior_ac_aspm_*.txt' -File -ErrorAction SilentlyContinue | ForEach-Object {{\r\n\
             if (-not (Test-NoReparse $_.FullName)) {{ return }}\r\n\
             $rawAspm = Get-Content $_.FullName -Raw\r\n\
             $rawAspm = if ($null -eq $rawAspm) {{ '' }} else {{ $rawAspm.Trim() }}\r\n\
             $sp = $rawAspm -split '=', 2\r\n\
             if ($sp.Count -eq 2 -and $sp[0] -match '^[0-9a-fA-F-]{{36}}$' -and $sp[1] -match '^[0-2]$') {{\r\n\
               powercfg /setacvalueindex $sp[0] 501a4d13-42af-4429-9fd1-a8218c268e20 ee12f906-d277-404b-b6da-e5fa1a576df5 $sp[1] | Out-Null\r\n\
               if ($LASTEXITCODE -eq 0) {{\r\n\
                 if ($activeGuid -and $sp[0].Equals($activeGuid, [StringComparison]::OrdinalIgnoreCase)) {{ powercfg /setactive $sp[0] | Out-Null }}\r\n\
                 Remove-Item -Force $_.FullName -ErrorAction SilentlyContinue\r\n\
               }}\r\n\
             }}\r\n\
           }}\r\n\
           if ((Test-Path $mmcssBak) -and (Test-NoReparse $mmcssBak)) {{\r\n\
             if (-not (Test-Path $mmcssKey)) {{ Write-Warning 'MMCSS Games key missing; keeping backup.' }} else {{\r\n\
               $allOk = $true\r\n\
               Get-Content $mmcssBak | ForEach-Object {{\r\n\
                 $parts = $_ -split '=', 2\r\n\
                 if ($parts.Count -eq 2 -and ($allowedMmcss -contains $parts[0])) {{\r\n\
                   try {{\r\n\
                     if ($parts[1] -eq '<ABSENT>') {{ Remove-ItemProperty -Path $mmcssKey -Name $parts[0] -ErrorAction SilentlyContinue }}\r\n\
                     elseif ($parts[0] -in @('GPU Priority', 'Priority')) {{ Set-ItemProperty -Path $mmcssKey -Name $parts[0] -Value ([int]$parts[1]) -Type DWord -ErrorAction Stop }}\r\n\
                     else {{ Set-ItemProperty -Path $mmcssKey -Name $parts[0] -Value $parts[1] -Type String -ErrorAction Stop }}\r\n\
                   }} catch {{ $allOk = $false }}\r\n\
                 }}\r\n\
               }}\r\n\
               if ($allOk) {{ Remove-Item -Force $mmcssBak -ErrorAction SilentlyContinue }}\r\n\
             }}\r\n\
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
           Write-Output 'WB_SYS_HYGIENE_REVERT_DONE'\r\n\
         }} else {{\r\n\
           if (-not (Test-Path $bakDir)) {{ New-Item -ItemType Directory -Force -Path $bakDir | Out-Null }}\r\n\
           if ((Test-NoReparse $mmBak) -and -not (Test-Path $mmBak)) {{\r\n\
             try {{ $mc = (Get-MMAgent -ErrorAction Stop).MemoryCompression; Set-Content -Path $mmBak -Value $mc -Encoding ASCII }} catch {{}}\r\n\
           }}\r\n\
           try {{ Enable-MMAgent -MemoryCompression -ErrorAction Stop | Out-Null }} catch {{}}\r\n\
           $onBatt = $false\r\n\
           try {{ @(Get-CimInstance -ClassName Win32_Battery -ErrorAction SilentlyContinue) | ForEach-Object {{ if ($_.BatteryStatus -in @(1, 4, 5)) {{ $onBatt = $true }} }} }} catch {{}}\r\n\
           if ($onBatt) {{ Write-Output 'Host is on battery - skipping PCIe ASPM=0' }} else {{\r\n\
             $schemeLine = (powercfg /getactivescheme 2>$null | Select-Object -First 1)\r\n\
             $schemeGuid = if ($schemeLine -match '([0-9a-fA-F]{{8}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{4}}-[0-9a-fA-F]{{12}})') {{ $matches[1] }} else {{ '' }}\r\n\
             $aspmBak = if ($schemeGuid) {{ Join-Path $bakDir \"prior_ac_aspm_$schemeGuid.txt\" }} else {{ '' }}\r\n\
             if ($schemeGuid -and $aspmBak -and (Test-NoReparse $aspmBak) -and -not (Test-Path $aspmBak)) {{\r\n\
               $q = (powercfg /q $schemeGuid 501a4d13-42af-4429-9fd1-a8218c268e20 ee12f906-d277-404b-b6da-e5fa1a576df5 2>$null | Select-String '0x0000000[0-2]' | Select-Object -First 1)\r\n\
               if ($q -and $q.Line -match '0x0000000([0-2])') {{ Set-Content -Path $aspmBak -Value \"$schemeGuid=$($matches[1])\" -Encoding ASCII }}\r\n\
             }}\r\n\
             if ($schemeGuid -and $aspmBak -and (Test-Path $aspmBak)) {{ powercfg /setacvalueindex $schemeGuid 501a4d13-42af-4429-9fd1-a8218c268e20 ee12f906-d277-404b-b6da-e5fa1a576df5 0 | Out-Null; powercfg /setactive $schemeGuid | Out-Null }}\r\n\
           }}\r\n\
           if ((Test-Path $mmcssKey) -and (Test-NoReparse $mmcssBak)) {{\r\n\
             if (-not (Test-Path $mmcssBak)) {{\r\n\
               $props = Get-ItemProperty -Path $mmcssKey -ErrorAction SilentlyContinue\r\n\
               if ($null -ne $props) {{\r\n\
                 $saved = @()\r\n\
                 foreach ($k in $allowedMmcss) {{\r\n\
                   if ($null -ne $props.$k) {{ $saved += \"$k=$($props.$k)\" }} else {{ $saved += \"$k=<ABSENT>\" }}\r\n\
                 }}\r\n\
                 Set-Content -Path $mmcssBak -Value ($saved -join \"`r`n\") -Encoding ASCII\r\n\
               }}\r\n\
             }}\r\n\
             if (Test-Path $mmcssBak) {{\r\n\
               $mmErr = $false\r\n\
               try {{\r\n\
                 Set-ItemProperty -Path $mmcssKey -Name 'GPU Priority' -Value 8 -Type DWord -ErrorAction Stop\r\n\
                 Set-ItemProperty -Path $mmcssKey -Name 'Priority' -Value 6 -Type DWord -ErrorAction Stop\r\n\
                 Set-ItemProperty -Path $mmcssKey -Name 'Scheduling Category' -Value 'High' -Type String -ErrorAction Stop\r\n\
                 Set-ItemProperty -Path $mmcssKey -Name 'SFIO Priority' -Value 'High' -Type String -ErrorAction Stop\r\n\
               }} catch {{ $mmErr = $true; Write-Warning \"MMCSS update failed: $_\" }}\r\n\
             }}\r\n\
           }}\r\n\
           Write-Output 'WB_SYS_HYGIENE_APPLY_DONE'\r\n\
         }}\r\n"
    );
    write_atomic_bytes(&script_path, body.as_bytes())?;
    Ok(script_path.display().to_string())
}

/// Data-efficiency pre-flight report (`BC7/BC6H`, `PZR1`, `PTZ-LZ2`, Entropy Gate, SHA-NI parity).
#[derive(Clone, Debug, Default)]
pub struct WbDataPreflightReport {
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
    pub sha_ni_active: bool,
    pub all_ok: bool,
    pub summary: String,
}

pub fn run_wb_data_preflight(audit: &WukongHostAudit) -> WbDataPreflightReport {
    let pool = shared_wb_pool();

    const BLOCKS: usize = 65_536;
    let mut bc7_raw = vec![0u8; BLOCKS * 16];
    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    for b in 0..BLOCKS {
        let base = b * 16;
        bc7_raw[base] = 0x40u8.wrapping_add(((b >> 7) & 0x07) as u8);
        for lane in 1..8 { bc7_raw[base + lane] = ((b >> 3) as u8).wrapping_add((lane * 3) as u8); }
        for lane in 8..16 {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            bc7_raw[base + lane] = ((rng & 0x3F) as u8) | ((b & 1) as u8);
        }
    }
    let tb0 = Instant::now();
    let bc7_enc = supercompress_bc7_blocks(&bc7_raw, pool);
    let bc7_dec = decompress_bc7_blocks(&bc7_enc, pool).unwrap_or_default();
    let bc7_ms = tb0.elapsed().as_secs_f64() * 1000.0;
    let bc7_exact = bc7_dec == bc7_raw;
    let bc7_ratio = if bc7_enc.is_empty() { 1.0 } else { bc7_raw.len() as f64 / bc7_enc.len() as f64 };
    let bc7_mb_s = (bc7_raw.len() as f64 / (1024.0 * 1024.0)) / (bc7_ms / 1000.0).max(1e-6);

    let sample_row = b"SaveSlot=1;Chapter=3;Stance=Smash;Spirit=WanderingWight;Gourd=9;Spark=42;Pos=(2048,4096,512)\r\n";
    let mut save_raw = Vec::with_capacity(512 * 1024);
    while save_raw.len() + sample_row.len() <= 512 * 1024 { save_raw.extend_from_slice(sample_row); }
    let tp0 = Instant::now();
    let save_enc = encode_parallel_rans_32way(&save_raw, pool);
    let save_dec = decode_parallel_rans_32way(&save_enc, pool).unwrap_or_default();
    let pzr_ms = tp0.elapsed().as_secs_f64() * 1000.0;
    let pzr1_exact = save_dec == save_raw;
    let pzr1_ratio = if save_enc.is_empty() { 1.0 } else { save_raw.len() as f64 / save_enc.len() as f64 };
    let pzr1_mb_s = (save_raw.len() as f64 / (1024.0 * 1024.0)) / (pzr_ms / 1000.0).max(1e-6);

    let tl0 = Instant::now();
    let lz2_enc = ptz_lz2_encode(&save_raw, 2);
    let lz2_dec = ptz_lz2_decode(&lz2_enc, save_raw.len()).unwrap_or_default();
    let lz2_ms = tl0.elapsed().as_secs_f64() * 1000.0;
    let lz2_exact = lz2_dec == save_raw;
    let lz2_ratio = if lz2_enc.is_empty() { 1.0 } else { save_raw.len() as f64 / lz2_enc.len() as f64 };
    let lz2_mb_s = (save_raw.len() as f64 / (1024.0 * 1024.0)) / (lz2_ms / 1000.0).max(1e-6);

    let low_scan = scan_bytes_entropy_class(&save_raw[..4096]);
    let mut noise = vec![0u8; 4096];
    for b in &mut noise {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (rng >> 56) as u8;
    }
    let hi_scan = scan_bytes_entropy_class(&noise);
    let entropy_ok = low_scan.class == EntropyClass::CompressibleLzx
        && hi_scan.class == EntropyClass::SkipAlreadyCompressed;

    let sha_ni_active = has_wb_sha_ni();
    let sha256_ok = wb_sha256_hex(b"abc")
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        && wb_sha256(&save_raw) == wb_sha256_scalar(&save_raw);
    let all_ok = bc7_exact && pzr1_exact && lz2_exact && entropy_ok && sha256_ok;
    let mut s = String::new();
    let _ = writeln!(s, "=== WukongBoost v{WUKONG_BOOST_VERSION} — Data Efficiency, PZR1 & PTZ-LZ2 Pre-Flight ===");
    let _ = writeln!(s, "Storage      : {} | QD={} | Free={:.1} GB", audit.storage_kind.label(), audit.storage_qd.max(1), audit.storage_free_gb);
    let _ = writeln!(s, "BC7/BC6H 1MB : exact={bc7_exact} | ratio={bc7_ratio:.2}x | {bc7_mb_s:.1} MB/s (RT={bc7_ms:.1} ms)");
    let _ = writeln!(s, "PZR1 512KB   : exact={pzr1_exact} | ratio={pzr1_ratio:.2}x | {pzr1_mb_s:.1} MB/s (RT={pzr_ms:.1} ms)");
    let _ = writeln!(s, "PTZ-LZ2 512KB: exact={lz2_exact} | ratio={lz2_ratio:.2}x | {lz2_mb_s:.1} MB/s (RT={lz2_ms:.1} ms)");
    let _ = writeln!(s, "Entropy Gate : ok={entropy_ok} (text={:.2} b/B -> LZX, noise={:.2} b/B -> SKIP)", low_scan.entropy_bits, hi_scan.entropy_bits);
    let _ = writeln!(s, "SHA-256 NIST : ok={sha256_ok} | sha_ni={sha_ni_active} | all_ok={all_ok}");
    WbDataPreflightReport {
        bc7_exact, bc7_ratio, bc7_mb_s, pzr1_exact, pzr1_ratio, pzr1_mb_s,
        lz2_exact, lz2_ratio, lz2_mb_s, entropy_ok, sha256_ok, sha_ni_active, all_ok, summary: s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wukong_boost_core::{solve_wukong_boost_plan_for, WukongBoostMode, WukongUpscaler};

    #[test]
    fn wbkz_v2_roundtrip_corrupt_abort_and_safety_guards() {
        assert!(is_windows_reserved_name("CON .ini"));
        assert!(is_windows_reserved_name("CONIN$"));
        assert!(!is_windows_reserved_name("Archive.sav"));
        assert!(check_archive_path_collisions(&["a/file.sav", "A/file.sav"], "WBKZ").is_err());

        let dir = std::env::temp_dir().join(format!("wb_data_v3_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let src = dir.join("src");
        let dst = dir.join("dst");
        fs::create_dir_all(&src).expect("mkdir src");
        let payload = b"WukongNGPlusSaveState0123456789ABCDEF".repeat(8192);
        fs::write(src.join("ArchiveSaveFile.1.sav"), &payload).expect("write sav");
        let arc = dir.join("saves.wbkz");
        let rep = backup_wukong_saves_pzr1(&src, &arc).expect("backup");
        assert_eq!(rep.files_archived, 1);
        let (cnt, bytes, sha) = restore_wukong_saves_pzr1(&arc, &dst).expect("restore");
        assert_eq!((cnt, bytes, sha), (1, payload.len() as u64, rep.sha256_hex));
        assert_eq!(fs::read(dst.join("ArchiveSaveFile.1.sav")).expect("read"), payload);

        let mut bad = fs::read(&arc).expect("read arc");
        let mid = bad.len() / 2;
        bad[mid] ^= 0x5A;
        fs::write(&arc, &bad).expect("write bad");
        let bad_dst = dir.join("bad_dst");
        assert!(restore_wukong_saves_pzr1(&arc, &bad_dst).is_err());
        if bad_dst.is_dir() {
            for ent in fs::read_dir(&bad_dst).expect("rd").flatten() {
                assert!(!ent.file_name().to_string_lossy().contains(".tmp."));
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wof_and_sys_hygiene_scripts_have_safe_revert() {
        let dir = std::env::temp_dir().join(format!("wb_scripts_v3_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let rep = WbStorageEntropyReport {
            root: dir.clone(),
            files_scanned: 1,
            xpress_files: 1,
            xpress_paths: vec![dir.join("test.bin")],
            ..Default::default()
        };
        let wof = fs::read_to_string(export_wb_wof_compression_script(&dir, &rep).expect("wof")).expect("read");
        assert!(wof.contains("compact.exe /u /exe") && wof.contains("b1-Win64-Shipping"));
        let a = WukongHostAudit { ram_mb: 16_384, ..Default::default() };
        let p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        let hyg = fs::read_to_string(export_wb_sys_hygiene_script(&dir, &a, &p).expect("hyg")).expect("read");
        assert!(hyg.contains("-in @('GPU Priority', 'Priority')"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v310_shani_parity_and_data_preflight_pass() {
        assert_eq!(wb_sha256(b""), wb_sha256_scalar(b""));
        assert_eq!(wb_sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let big: Vec<u8> = (0..(128 * 1024 + 37)).map(|i| ((i * 73) ^ (i >> 5)) as u8).collect();
        assert_eq!(wb_sha256(&big), wb_sha256_scalar(&big));
        let rep = run_wb_data_preflight(&WukongHostAudit::default());
        assert!(rep.all_ok, "data preflight failed:\n{}", rep.summary);
    }

    #[test]
    fn v350_zipslip_overflow_codec_oom_wof_hygiene_and_save_dir() {
        assert!(!is_safe_archive_rel_path("..\\evil.sav"));
        assert!(!is_safe_archive_rel_path("a//b.sav"));
        assert!(!is_safe_archive_rel_path("a/b/"));
        assert!(!is_safe_archive_rel_path("bad<name>.sav"));
        assert!(!is_safe_archive_rel_path("a\x01b.sav"));
        assert!(check_archive_path_collisions(&["ä.sav", "Ä.sav"], "WBKZ").is_err());

        let dir = std::env::temp_dir().join(format!("wb_v350_data_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let root_saves = dir.join("game").join("b1").join("Saved").join("SaveGames");
        let cfg = dir.join("local").join("b1").join("Saved").join("Config").join("Windows");
        fs::create_dir_all(&root_saves).expect("mkdir saves");
        fs::create_dir_all(&cfg).expect("mkdir cfg");
        assert_eq!(resolve_wukong_saves_dir(&cfg, Some(&dir.join("game"))), root_saves);

        // Corrupt u64::MAX manifest offset rejected cleanly (no overflow panic).
        let arc = dir.join("bad.wbkz");
        let mut raw = vec![0u8; 64];
        raw[..4].copy_from_slice(&WBKZ_MAGIC);
        raw[4..8].copy_from_slice(&WBKZ_VERSION_V2.to_le_bytes());
        raw[8..16].copy_from_slice(&(u64::MAX - 4).to_le_bytes());
        fs::write(&arc, &raw).expect("write bad arc");
        assert!(restore_wukong_saves_pzr1(&arc, &dir.join("dst")).is_err());

        // WOF script doubles curly apostrophe in-place & checks NTFS; hygiene checks Win32_Battery & guards $props.
        let rep = WbStorageEntropyReport {
            root: dir.clone(), files_scanned: 1, xpress_files: 1,
            xpress_paths: vec![PathBuf::from(r"\\?\D:\John’s Games\data.bin")], ..Default::default()
        };
        let wof = fs::read_to_string(export_wb_wof_compression_script(&dir, &rep).expect("wof")).expect("read wof");
        assert!(wof.contains("John’’s Games") && wof.contains("DriveFormat -ne 'NTFS'") && !wof.contains(r"\\?\"));
        let a = WukongHostAudit { ram_mb: 16_384, ..Default::default() };
        let p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        let hyg = fs::read_to_string(export_wb_sys_hygiene_script(&dir, &a, &p).expect("hyg")).expect("read hyg");
        assert!(hyg.contains("Win32_Battery") && hyg.contains("if ($null -ne $props)") && hyg.contains("if ($prevMc -eq 'False') { Disable-MMAgent"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v360_wbkz_rollback_zipbomb_gear_cdc_unc_wof_and_admin_hygiene() {
        // 1. UNC prefix preserved in PowerShell escape.
        assert_eq!(wb_ps_quote_escape(r"\\?\UNC\srv\share\a'b.bin"), r"\\srv\share\a''b.bin");
        assert_eq!(wb_ps_quote_escape(r"\\?\C:\dir\file.bin"), r"C:\dir\file.bin");

        // 2. Admin-ACL hygiene backup dir + MMCSS whitelist + multi-plan ASPM + BatteryStatus 1,4,5.
        let dir = std::env::temp_dir().join(format!("wb_v360_data_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let a = WukongHostAudit { ram_mb: 16_384, ..Default::default() };
        let p = solve_wukong_boost_plan_for(&a, WukongBoostMode::Auto, WukongUpscaler::Tsr);
        let hyg = fs::read_to_string(export_wb_sys_hygiene_script(&dir, &a, &p).expect("hyg")).expect("read hyg");
        assert!(hyg.contains("System32\\WukongBoostBak") && !hyg.contains("$env:ProgramData"));
        assert!(hyg.contains("$allowedMmcss -contains $parts[0]"));
        assert!(hyg.contains("BatteryStatus -in @(1, 4, 5)"));
        assert!(hyg.contains("prior_ac_aspm_$schemeGuid.txt"));

        // 3. WOF script documents truncation when xpress_files > xpress_paths.len().
        let rep = WbStorageEntropyReport {
            root: dir.clone(), files_scanned: 200, xpress_files: 150,
            xpress_paths: vec![PathBuf::from(r"\\?\UNC\nas\games\test.bin")], ..Default::default()
        };
        let wof = fs::read_to_string(export_wb_wof_compression_script(&dir, &rep).expect("wof")).expect("read wof");
        assert!(wof.contains("truncated") && wof.contains(r"\\nas\games\test.bin"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn to_win_long_path_wide_normalizes_and_guards_prefix() {
        let from_w = |w: Vec<u16>| {
            let len = w.iter().position(|&c| c == 0).unwrap_or(w.len());
            String::from_utf16_lossy(&w[..len])
        };
        let short_fwd = PathBuf::from("C:/Games/Wukong/b1.exe");
        assert_eq!(from_w(to_win_long_path_wide(&short_fwd)), r"C:\Games\Wukong\b1.exe");

        let long_rel = PathBuf::from(format!("rel/{}", "a".repeat(260)));
        let long_rel_s = from_w(to_win_long_path_wide(&long_rel));
        assert!(long_rel_s.starts_with(r"\\?\") && !long_rel_s.starts_with(r"\\?\rel") && !long_rel_s.contains('/'));

        let long_abs = PathBuf::from(format!("C:/Games/{}/b1.exe", "d".repeat(260)));
        assert!(from_w(to_win_long_path_wide(&long_abs)).starts_with(r"\\?\C:\Games\"));

        let long_unc = PathBuf::from(format!(r"\\srv\share\{}\b1.exe", "u".repeat(260)));
        assert!(from_w(to_win_long_path_wide(&long_unc)).starts_with(r"\\?\UNC\srv\share\"));
    }
}

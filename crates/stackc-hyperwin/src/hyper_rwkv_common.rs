//! Shared canonical math, quantization, codec, and HTTP-tool helpers for `hyper_rwkv_*`.
//!
//! Eliminates cross-module duplication across `hyper_rwkv_assist`, `hyper_rwkv_memory`,
//! `hyper_rwkv_mem16m`, `hyper_rwkv_learn`, and `hyper_rwkv_setup`.
//! Pure Rust `std`, `fan_out = 3`, zero `.unwrap()`.

use std::path::PathBuf;

use stackc::hyperfocal::hf_asinh_fast_f32;
use stackc::ptz_codecs::{ptz_crans_encode, ptz_lz2_encode, ptz_o1rans_encode};

pub use stackc::deep_io::{configure_hidden_command, fnv1a_64 as fnv64};

/// Quantizes a 64-D float vector clamped to `[-1, 1]` into symmetric `i8` Q8 coordinates.
#[inline]
pub fn f32_to_q8(v: &[f32; 64]) -> [i8; 64] {
    let mut out = [0i8; 64];
    for i in 0..64 {
        let x = if v[i].is_finite() { v[i] } else { 0.0 };
        out[i] = (x.clamp(-1.0, 1.0) * 127.0).round() as i8;
    }
    out
}

/// Dequantizes a 64-D symmetric `i8` Q8 vector back into `[-1, 1]` floats.
#[inline]
pub fn q8_to_f32(q: &[i8; 64]) -> [f32; 64] {
    let mut out = [0.0_f32; 64];
    for i in 0..64 {
        out[i] = (q[i] as f32) / 127.0;
    }
    out
}

/// Cosine similarity between two 64-D symmetric `i8` Q8 vectors (`0.0` if either is zero).
#[inline]
pub fn cos_q8(a: &[i8; 64], b: &[i8; 64]) -> f32 {
    let (mut dot, mut na, mut nb) = (0i32, 0i32, 0i32);
    for i in 0..64 {
        let x = a[i] as i32;
        let y = b[i] as i32;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0 || nb == 0 {
        return 0.0;
    }
    (dot as f32) / (((na as f32) * (nb as f32)).sqrt().max(1.0))
}

/// Normalizes 16 packed `S^3` 4-D glome quaternions using smooth `asinh` radial compression.
pub fn normalize_s3_64(v: &mut [f32; 64]) {
    for k in 0..16usize {
        let o = k * 4;
        let sq = v[o] * v[o] + v[o + 1] * v[o + 1] + v[o + 2] * v[o + 2] + v[o + 3] * v[o + 3];
        if sq > 1e-12 {
            let r = sq.sqrt();
            let s = hf_asinh_fast_f32(r).min(1.0) / r;
            for j in 0..4usize {
                v[o + j] *= s;
            }
        }
    }
}

/// Picks the smallest lossless codec among raw (`0`), LZ2 (`1`), O1-rANS (`2`), and C-rANS (`3`).
pub fn encode_best_codec_bytes(raw: &[u8]) -> (u8, Vec<u8>) {
    let mut best_c = 0u8;
    let mut best = raw.to_vec();
    if raw.len() >= 48 {
        let lz = ptz_lz2_encode(raw, 4);
        if lz.len() < best.len() {
            best_c = 1;
            best = lz;
        }
        if let Some(o1) = ptz_o1rans_encode(raw) {
            if o1.len() < best.len() {
                best_c = 2;
                best = o1;
            }
        }
        let cr = ptz_crans_encode(raw);
        if cr.len() < best.len() {
            best_c = 3;
            best = cr;
        }
    }
    (best_c, best)
}

/// Picks the smallest lossless codec for UTF-8 text (matching `hyper_rwkv_memory`'s LZ2-min2 path).
pub fn encode_best_codec_text(text: &str) -> (u8, u32, Vec<u8>) {
    let raw = text.as_bytes();
    let mut best_codec = 0u8;
    let mut best = raw.to_vec();
    let thresh = raw.len().saturating_sub(1);
    let lz2 = ptz_lz2_encode(raw, 2);
    if lz2.len() < thresh && lz2.len() < best.len() {
        best_codec = 1;
        best = lz2;
    }
    if let Some(o1) = ptz_o1rans_encode(raw) {
        if o1.len() < thresh && o1.len() < best.len() {
            best_codec = 2;
            best = o1;
        }
    }
    let cr = ptz_crans_encode(raw);
    if cr.len() < thresh && cr.len() < best.len() {
        best_codec = 3;
        best = cr;
    }
    (best_codec, raw.len() as u32, best)
}

/// Locates the Windows System32 `curl.exe` when present, falling back to `PATH`.
pub fn find_curl_exe() -> PathBuf {
    let sys = PathBuf::from(r"C:\Windows\System32\curl.exe");
    if sys.is_file() {
        sys
    } else {
        PathBuf::from("curl.exe")
    }
}

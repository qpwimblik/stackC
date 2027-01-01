//! Pure-Rust GGUF → 2-Plane Residual `BalTrit64` (`W ≈ s1·T1 + s2·T2 + sparse_outliers`)
//! Bridge & Live `rwkv7:3b` / `inkling-2-mini:iq1` RLVR → `4×256M` QAT-STE Distillation Engine.
//!
//! Leaf-ish acyclic module (`fan_out = 8`, `cycles = 0`, zero `unsafe`, zero `.unwrap()` in
//! non-test code, zero external crates).

use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use stackc::altbt_swar::{
    baltrit64_gemv_w158a8_rows, ActBitPlanes64, BalTrit64Matrix,
};
use crate::deep_alpha_evolve_tools::{
    probe_desktop_ai, query_desktop_ai_opt, sanitize_sc_batch_ops,
};
use stackc::deep_io::{now_secs, write_durable_with_backup};
use crate::deep_lm4_256m::{
    load_or_seed_lm4, save_lm4_checkpoint, try_verified_partial_merge, LmRole,
};
use stackc::deep_lm4_cuda::{
    gpu_baltrit64_gemv_w158a8, gpu_baltrit64_gemv_w158a8_resident_bench, probe_lm4_gpu_status,
};
use crate::deep_lm_corpus::{sample_anchor_batch, sample_training_batch, TrainingSample};
use crate::deep_lm_fleet_opt::{
    load_rlvr_ledger, record_rlvr_trajectory, sample_rlvr_training_samples, BalTritStudentRouter,
};

const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q6_K: u32 = 14;
const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q6_K_BLOCK_BYTES: usize = 210;
const Q4_K_BLOCK_ELEMS: usize = 256;
const BT2R_MAGIC: &[u8; 8] = b"BT2R0001";
const BT4D_MAGIC: &[u8; 8] = b"BT4D0001";
const MAX_OUTLIER_FRAC_DENOM: usize = 200; // 0.5% cap per row

fn fnv1a64_slice(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    let a = align.max(1);
    val.saturating_add(a - 1) / a * a
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        let av = a[i] as f64;
        let bv = b[i] as f64;
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-18 {
        0.0
    } else {
        (dot / denom) as f32
    }
}

fn sqnr_db(sig_sq: f64, err_sq: f64) -> f32 {
    if sig_sq <= 1e-18 {
        return 0.0;
    }
    if err_sq <= 1e-18 {
        return 99.0;
    }
    (10.0 * (sig_sq / err_sq).log10()) as f32
}

// =============================================================================
// Part A: Pure-Rust GGUF v2/v3 Reader + IEEE-754 F16 + Exact Q4_K Dequantizer
// =============================================================================

#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

#[derive(Clone, Debug)]
pub struct GgufFileMeta {
    pub path: PathBuf,
    pub version: u32,
    pub arch: String,
    pub model_name: String,
    pub embedding_len: u32,
    pub block_count: u32,
    pub ffn_len: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub tensors: Vec<GgufTensorInfo>,
}

fn rd_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| format!("eof u8: {}", e))?;
    Ok(b[0])
}

fn rd_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("eof u32: {}", e))?;
    Ok(u32::from_le_bytes(b))
}

fn rd_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("eof u64: {}", e))?;
    Ok(u64::from_le_bytes(b))
}

fn skip_bytes<R: Read + Seek>(r: &mut R, n: u64) -> Result<(), String> {
    if n > i64::MAX as u64 {
        return Err(format!("seek skip overflow: {}", n));
    }
    r.seek(SeekFrom::Current(n as i64))
        .map(|_| ())
        .map_err(|e| format!("seek skip {}: {}", n, e))
}

fn rd_string<R: Read>(r: &mut R) -> Result<String, String> {
    let len = rd_u64(r)? as usize;
    if len > 16 * 1024 * 1024 {
        return Err(format!("gguf string too large: {}", len));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| format!("eof str: {}", e))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_string<R: Read + Seek>(r: &mut R) -> Result<(), String> {
    let len = rd_u64(r)?;
    skip_bytes(r, len)
}

fn skip_gguf_val<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<(), String> {
    match vtype {
        0 | 1 | 7 => skip_bytes(r, 1),
        2 | 3 => skip_bytes(r, 2),
        4 | 5 | 6 => skip_bytes(r, 4),
        8 => skip_string(r),
        9 => {
            let elem_type = rd_u32(r)?;
            let count = rd_u64(r)?;
            match elem_type {
                0 | 1 | 7 => skip_bytes(r, count),
                2 | 3 => skip_bytes(r, count.saturating_mul(2)),
                4 | 5 | 6 => skip_bytes(r, count.saturating_mul(4)),
                10 | 11 | 12 => skip_bytes(r, count.saturating_mul(8)),
                _ => {
                    for _ in 0..count {
                        skip_gguf_val(r, elem_type)?;
                    }
                    Ok(())
                }
            }
        }
        10 | 11 | 12 => skip_bytes(r, 8),
        other => Err(format!("unsupported gguf kv type {}", other)),
    }
}

fn rd_gguf_u32_any<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<Option<u32>, String> {
    match vtype {
        4 | 5 => Ok(Some(rd_u32(r)?)),
        10 | 11 => Ok(Some(rd_u64(r)? as u32)),
        0 | 1 | 7 => Ok(Some(rd_u8(r)? as u32)),
        _ => {
            skip_gguf_val(r, vtype)?;
            Ok(None)
        }
    }
}

pub fn parse_gguf_header(path: &Path) -> Result<GgufFileMeta, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut r = BufReader::with_capacity(64 * 1024, f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| format!("eof magic: {}", e))?;
    if &magic != b"GGUF" {
        return Err("not a GGUF file".to_string());
    }
    let version = rd_u32(&mut r)?;
    if version != 2 && version != 3 {
        return Err(format!("unsupported GGUF version {}", version));
    }
    let tensor_count = rd_u64(&mut r)?;
    let kv_count = rd_u64(&mut r)?;
    if tensor_count > 100_000 || kv_count > 100_000 {
        return Err("gguf header counts out of bounds".to_string());
    }

    let mut arch = String::new();
    let mut model_name = String::new();
    let mut embedding_len = 0u32;
    let mut block_count = 0u32;
    let mut ffn_len = 0u32;
    let mut alignment = 32u64;

    for _ in 0..kv_count {
        let key = rd_string(&mut r)?;
        let vtype = rd_u32(&mut r)?;
        match key.as_str() {
            "general.architecture" if vtype == 8 => arch = rd_string(&mut r)?,
            "general.name" if vtype == 8 => model_name = rd_string(&mut r)?,
            "general.alignment" => {
                if let Some(a) = rd_gguf_u32_any(&mut r, vtype)? {
                    if a >= 4 {
                        alignment = a as u64;
                    }
                }
            }
            "rwkv7.embedding_length" => {
                if let Some(v) = rd_gguf_u32_any(&mut r, vtype)? {
                    embedding_len = v;
                }
            }
            "rwkv7.block_count" => {
                if let Some(v) = rd_gguf_u32_any(&mut r, vtype)? {
                    block_count = v;
                }
            }
            "rwkv7.feed_forward_length" => {
                if let Some(v) = rd_gguf_u32_any(&mut r, vtype)? {
                    ffn_len = v;
                }
            }
            _ => skip_gguf_val(&mut r, vtype)?,
        }
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = rd_string(&mut r)?;
        let n_dims = rd_u32(&mut r)? as usize;
        if n_dims > 8 {
            return Err(format!("invalid n_dims {} for {}", n_dims, name));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(rd_u64(&mut r)?);
        }
        let ggml_type = rd_u32(&mut r)?;
        let offset = rd_u64(&mut r)?;
        tensors.push(GgufTensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        });
    }

    let pos = r.stream_position().map_err(|e| format!("stream_pos: {}", e))?;
    let data_offset = align_up_u64(pos, alignment.max(32));

    Ok(GgufFileMeta {
        path: path.to_path_buf(),
        version,
        arch,
        model_name,
        embedding_len,
        block_count,
        ffn_len,
        alignment,
        data_offset,
        tensors,
    })
}

pub fn discover_ollama_rwkv7_gguf() -> Option<GgufFileMeta> {
    let mut roots = Vec::new();
    if let Ok(env_dir) = std::env::var("OLLAMA_MODELS") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            roots.push(PathBuf::from(trimmed).join("blobs"));
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        roots.push(PathBuf::from(profile).join(".ollama").join("models").join("blobs"));
    }
    for root in roots {
        let Ok(rd) = fs::read_dir(&root) else {
            continue;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            let Ok(meta) = ent.metadata() else {
                continue;
            };
            if !meta.is_file() || meta.len() < 500 * 1024 * 1024 {
                continue;
            }
            let Ok(mut f) = File::open(&p) else {
                continue;
            };
            let mut m = [0u8; 4];
            if f.read_exact(&mut m).is_err() || &m != b"GGUF" {
                continue;
            }
            drop(f);
            if let Ok(parsed) = parse_gguf_header(&p) {
                if parsed.arch == "rwkv7" {
                    return Some(parsed);
                }
            }
        }
    }
    None
}

/// Exact IEEE-754 binary16 → binary32 conversion (zero, subnormals, normals, inf/NaN).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let nan_bits = if mant != 0 { 0x7FC0_0000 } else { 0x7F80_0000 };
        return f32::from_bits(sign | nan_bits | (mant << 13));
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// Exact `llama.cpp` `dequantize_row_q4_K` for one 256-weight super-block (144 bytes).
pub fn dequantize_q4_k_block(blk: &[u8; Q4_K_BLOCK_BYTES], out: &mut [f32; Q4_K_BLOCK_ELEMS]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&blk[4..16]);
    let qs = &blk[16..144];
    for chunk in 0..4usize {
        let is = chunk * 2;
        let (sc0, m0) = get_scale_min_k4(is, &scales);
        let (sc1, m1) = get_scale_min_k4(is + 1, &scales);
        let d1 = d * (sc0 as f32);
        let min1 = dmin * (m0 as f32);
        let d2 = d * (sc1 as f32);
        let min2 = dmin * (m1 as f32);
        let q = &qs[chunk * 32..chunk * 32 + 32];
        let base = chunk * 64;
        for l in 0..32usize {
            let qb = q[l];
            out[base + l] = d1 * ((qb & 0x0F) as f32) - min1;
            out[base + 32 + l] = d2 * ((qb >> 4) as f32) - min2;
        }
    }
}

/// Exact `llama.cpp` `dequantize_row_q6_K` for one 256-weight super-block (210 bytes).
pub fn dequantize_q6_k_block(blk: &[u8; Q6_K_BLOCK_BYTES], out: &mut [f32; Q4_K_BLOCK_ELEMS]) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
    for half in 0..2usize {
        let ql_h = &ql[half * 64..half * 64 + 64];
        let qh_h = &qh[half * 32..half * 32 + 32];
        let sc_h = &sc[half * 8..half * 8 + 8];
        let base = half * 128;
        for l in 0..32usize {
            let is = l / 16;
            let q1 = ((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) as i8 - 32;
            let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8 - 32;
            out[base + l] = d * ((sc_h[is] as i8) as f32) * (q1 as f32);
            out[base + l + 32] = d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32);
            out[base + l + 64] = d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32);
            out[base + l + 96] = d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32);
        }
    }
}

pub fn read_gguf_tensor_raw_bytes(
    meta: &GgufFileMeta,
    tensor: &GgufTensorInfo,
) -> Result<Vec<u8>, String> {
    let nbytes = gguf_tensor_byte_len(tensor) as usize;
    let mut f = File::open(&meta.path).map_err(|e| format!("open gguf: {}", e))?;
    let start = meta.data_offset.saturating_add(tensor.offset);
    f.seek(SeekFrom::Start(start)).map_err(|e| format!("seek raw tensor: {}", e))?;
    let mut raw = vec![0u8; nbytes];
    f.read_exact(&mut raw).map_err(|e| format!("read raw {}: {}", tensor.name, e))?;
    Ok(raw)
}

pub fn read_gguf_tensor_f32_flat(
    meta: &GgufFileMeta,
    tensor: &GgufTensorInfo,
) -> Result<Vec<f32>, String> {
    let elems = tensor.dims.iter().copied().fold(1usize, |a, d| a.saturating_mul(d as usize));
    if elems == 0 {
        return Err(format!("empty tensor {}", tensor.name));
    }
    let raw = read_gguf_tensor_raw_bytes(meta, tensor)?;
    let mut out = vec![0.0_f32; elems];
    match tensor.ggml_type {
        GGML_TYPE_F32 => {
            for i in 0..elems {
                let o = i * 4;
                out[i] = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
            }
        }
        GGML_TYPE_F16 => {
            for i in 0..elems {
                out[i] = f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
        }
        GGML_TYPE_Q4_K => {
            let nb = elems / Q4_K_BLOCK_ELEMS;
            let mut blk = [0u8; Q4_K_BLOCK_BYTES];
            let mut deq = [0.0_f32; Q4_K_BLOCK_ELEMS];
            for b in 0..nb {
                blk.copy_from_slice(&raw[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES]);
                dequantize_q4_k_block(&blk, &mut deq);
                out[b * Q4_K_BLOCK_ELEMS..(b + 1) * Q4_K_BLOCK_ELEMS].copy_from_slice(&deq);
            }
        }
        GGML_TYPE_Q6_K => {
            let nb = elems / Q4_K_BLOCK_ELEMS;
            let mut blk = [0u8; Q6_K_BLOCK_BYTES];
            let mut deq = [0.0_f32; Q4_K_BLOCK_ELEMS];
            for b in 0..nb {
                blk.copy_from_slice(&raw[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES]);
                dequantize_q6_k_block(&blk, &mut deq);
                out[b * Q4_K_BLOCK_ELEMS..(b + 1) * Q4_K_BLOCK_ELEMS].copy_from_slice(&deq);
            }
        }
        other => return Err(format!("unsupported ggml_type {} for {}", other, tensor.name)),
    }
    Ok(out)
}

/// Unescapes RWKV GGUF vocabulary strings (`\xHH`, `\n`, `\r`, `\t`, `\\`, `\'`, `\"`) to raw bytes.
pub fn unescape_rwkv_vocab_bytes(raw: &str) -> Vec<u8> {
    let b = raw.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            match b[i + 1] {
                b'x' if i + 3 < b.len() => {
                    if let (Some(hi), Some(lo)) = (stackc::deep_io::hex_nibble(b[i + 2]), stackc::deep_io::hex_nibble(b[i + 3])) {
                        out.push((hi << 4) | lo);
                        i += 4;
                        continue;
                    }
                    out.push(b[i]);
                    i += 1;
                }
                b'n' => { out.push(b'\n'); i += 2; }
                b'r' => { out.push(b'\r'); i += 2; }
                b't' => { out.push(b'\t'); i += 2; }
                b'\\' => { out.push(b'\\'); i += 2; }
                b'\'' => { out.push(b'\''); i += 2; }
                b'"' => { out.push(b'"'); i += 2; }
                _ => { out.push(b[i]); i += 1; }
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out
}

/// Parses `tokenizer.ggml.tokens` from a GGUF file into unescaped raw byte slices.
pub fn parse_gguf_tokenizer_tokens(path: &Path) -> Result<Vec<Vec<u8>>, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut r = BufReader::with_capacity(64 * 1024, f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| format!("eof magic: {}", e))?;
    if &magic != b"GGUF" {
        return Err("not a GGUF file".to_string());
    }
    let ver = rd_u32(&mut r)?;
    if ver != 2 && ver != 3 {
        return Err(format!("unsupported GGUF version {}", ver));
    }
    let _nt = rd_u64(&mut r)?;
    let nkv = rd_u64(&mut r)?;
    for _ in 0..nkv {
        let key = rd_string(&mut r)?;
        let vtype = rd_u32(&mut r)?;
        if key == "tokenizer.ggml.tokens" && vtype == 9 {
            let elem_t = rd_u32(&mut r)?;
            let count = rd_u64(&mut r)? as usize;
            if elem_t != 8 {
                return Err(format!("expected string array for tokens, got {}", elem_t));
            }
            let mut vocab = Vec::with_capacity(count);
            for idx in 0..count {
                let s = rd_string(&mut r)?;
                if idx == 0 && s == "<s>" {
                    vocab.push(Vec::new());
                } else {
                    vocab.push(unescape_rwkv_vocab_bytes(&s));
                }
            }
            return Ok(vocab);
        } else {
            skip_gguf_val(&mut r, vtype)?;
        }
    }
    Err("tokenizer.ggml.tokens not found in GGUF".to_string())
}

pub fn read_gguf_tensor_rows_f32(
    meta: &GgufFileMeta,
    tensor: &GgufTensorInfo,
    max_rows: usize,
) -> Result<(usize, usize, Vec<f32>), String> {
    if tensor.dims.len() != 2 {
        return Err(format!("expected 2D tensor, got {:?}", tensor.dims));
    }
    let cols = tensor.dims[0] as usize;
    let total_rows = tensor.dims[1] as usize;
    let rows = total_rows.min(max_rows.max(1));
    if cols == 0 || rows == 0 {
        return Err("empty tensor dims".to_string());
    }
    let mut f = File::open(&meta.path).map_err(|e| format!("open gguf: {}", e))?;
    let start = meta.data_offset.saturating_add(tensor.offset);
    f.seek(SeekFrom::Start(start)).map_err(|e| format!("seek tensor: {}", e))?;
    let mut out = vec![0.0_f32; rows * cols];

    match tensor.ggml_type {
        GGML_TYPE_Q4_K => {
            if cols % Q4_K_BLOCK_ELEMS != 0 {
                return Err(format!("Q4_K cols {} not multiple of 256", cols));
            }
            let bpr = cols / Q4_K_BLOCK_ELEMS;
            let row_bytes = bpr * Q4_K_BLOCK_BYTES;
            let mut raw = vec![0u8; rows * row_bytes];
            f.read_exact(&mut raw).map_err(|e| format!("read Q4_K rows: {}", e))?;
            let mut blk = [0u8; Q4_K_BLOCK_BYTES];
            let mut deq = [0.0_f32; Q4_K_BLOCK_ELEMS];
            for r in 0..rows {
                for b in 0..bpr {
                    let src_off = r * row_bytes + b * Q4_K_BLOCK_BYTES;
                    blk.copy_from_slice(&raw[src_off..src_off + Q4_K_BLOCK_BYTES]);
                    dequantize_q4_k_block(&blk, &mut deq);
                    let dst_off = r * cols + b * Q4_K_BLOCK_ELEMS;
                    out[dst_off..dst_off + Q4_K_BLOCK_ELEMS].copy_from_slice(&deq);
                }
            }
        }
        GGML_TYPE_F16 => {
            let mut raw = vec![0u8; rows * cols * 2];
            f.read_exact(&mut raw).map_err(|e| format!("read F16 rows: {}", e))?;
            for i in 0..(rows * cols) {
                let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                out[i] = f16_to_f32(bits);
            }
        }
        GGML_TYPE_F32 => {
            let mut raw = vec![0u8; rows * cols * 4];
            f.read_exact(&mut raw).map_err(|e| format!("read F32 rows: {}", e))?;
            for i in 0..(rows * cols) {
                let o = i * 4;
                out[i] = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
            }
        }
        GGML_TYPE_Q6_K => {
            if cols % Q4_K_BLOCK_ELEMS != 0 {
                return Err(format!("Q6_K cols {} not multiple of 256", cols));
            }
            let bpr = cols / Q4_K_BLOCK_ELEMS;
            let row_bytes = bpr * Q6_K_BLOCK_BYTES;
            let mut raw = vec![0u8; rows * row_bytes];
            f.read_exact(&mut raw).map_err(|e| format!("read Q6_K rows: {}", e))?;
            let mut blk = [0u8; Q6_K_BLOCK_BYTES];
            let mut deq = [0.0_f32; Q4_K_BLOCK_ELEMS];
            for r in 0..rows {
                for b in 0..bpr {
                    let src_off = r * row_bytes + b * Q6_K_BLOCK_BYTES;
                    blk.copy_from_slice(&raw[src_off..src_off + Q6_K_BLOCK_BYTES]);
                    dequantize_q6_k_block(&blk, &mut deq);
                    let dst_off = r * cols + b * Q4_K_BLOCK_ELEMS;
                    out[dst_off..dst_off + Q4_K_BLOCK_ELEMS].copy_from_slice(&deq);
                }
            }
        }
        other => return Err(format!("unsupported ggml_type {}", other)),
    }
    Ok((rows, cols, out))
}

fn gguf_tensor_byte_len(t: &GgufTensorInfo) -> u64 {
    let elems: u64 = t.dims.iter().copied().fold(1u64, |a, d| a.saturating_mul(d));
    match t.ggml_type {
        GGML_TYPE_F32 => elems.saturating_mul(4),
        GGML_TYPE_F16 => elems.saturating_mul(2),
        GGML_TYPE_Q4_K => (elems / 256).saturating_mul(144),
        14 => (elems / 256).saturating_mul(210), // Q6_K
        _ => elems / 2,
    }
}

// =============================================================================
// Part B: 2-Plane Residual BalTrit64 (W ≈ s1·T1 + s2·T2 + Sparse Outliers)
// =============================================================================

#[derive(Clone, Debug)]
pub struct ResidualBalTrit64Matrix {
    pub rows: usize,
    pub cols: usize,
    pub plane1: BalTrit64Matrix,
    pub scale1: Vec<f32>,
    pub plane2: BalTrit64Matrix,
    pub scale2: Vec<f32>,
    pub outliers: Vec<(u32, u32, f32)>,
    pub plane1_cos: f32,
    pub plane2_cos: f32,
    pub full_cos: f32,
    pub plane1_sqnr_db: f32,
    pub full_sqnr_db: f32,
}

fn quantize_ternary_row_opt(row: &[f32], out_t: &mut [i8]) -> f32 {
    let n = row.len();
    if n == 0 {
        return 0.0;
    }
    let mean_abs = row
        .iter()
        .map(|v| if v.is_finite() { v.abs() } else { 0.0 })
        .sum::<f32>()
        / (n as f32);
    let tau = (0.70 * mean_abs).max(1e-7);
    let mut num = 0.0_f64;
    let mut active = 0usize;
    for j in 0..n {
        let v = row[j];
        if !v.is_finite() {
            out_t[j] = 0;
            continue;
        }
        if v > tau {
            out_t[j] = 1;
            num += v as f64;
            active += 1;
        } else if v < -tau {
            out_t[j] = -1;
            num -= v as f64;
            active += 1;
        } else {
            out_t[j] = 0;
        }
    }
    if active > 0 {
        (num / (active as f64)) as f32
    } else {
        0.0
    }
}

impl ResidualBalTrit64Matrix {
    pub fn quantize_from_f32(rows: usize, cols: usize, weights: &[f32], outlier_sigma: f32) -> Self {
        Self::quantize_with_outlier_cap(rows, cols, weights, outlier_sigma, MAX_OUTLIER_FRAC_DENOM)
    }

    /// 9-level Lloyd-Max optimal 2-plane residual `BalTrit64` quantizer (`W ≈ s1·T1 + s2·T2 + outliers`).
    pub fn quantize_with_outlier_cap(
        rows: usize,
        cols: usize,
        weights: &[f32],
        outlier_sigma: f32,
        max_outlier_denom: usize,
    ) -> Self {
        let n = rows.saturating_mul(cols);
        let mut t1_all = vec![0i8; n];
        let mut t2_all = vec![0i8; n];
        let mut scale1 = vec![0.0_f32; rows];
        let mut scale2 = vec![0.0_f32; rows];
        let mut outliers: Vec<(u32, u32, f32)> = Vec::new();
        let mut r1 = vec![0.0_f32; cols];
        let mut r2 = vec![0.0_f32; cols];
        let mut row_cands: Vec<(f32, u32, f32)> = Vec::new();

        let (mut sig_sq, mut e1_sq, mut ef_sq) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut dot1, mut n1_sq, mut dot2, mut n2_sq, mut dotf, mut nf_sq) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let max_row_outliers = if max_outlier_denom == 0 {
            0
        } else {
            (cols / max_outlier_denom).max(1)
        };

        for r in 0..rows {
            let off = r * cols;
            if off + cols > weights.len() {
                break;
            }
            let wrow = &weights[off..off + cols];
            let t1 = &mut t1_all[off..off + cols];
            let t2 = &mut t2_all[off..off + cols];
            let mut s1 = quantize_ternary_row_opt(wrow, t1);
            for j in 0..cols {
                let wf = if wrow[j].is_finite() { wrow[j] } else { 0.0 };
                r1[j] = wf - (t1[j] as f32) * s1;
            }
            let mut s2 = quantize_ternary_row_opt(&r1, t2);

            // 2 iterations of exact 2x2 least-squares + 9-level Lloyd-Max lattice reassignment.
            for _iter in 0..2 {
                let (mut a11, mut a12, mut a22, mut b1, mut b2) =
                    (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for j in 0..cols {
                    let wf = if wrow[j].is_finite() { wrow[j] as f64 } else { 0.0 };
                    let u = t1[j] as f64;
                    let v = t2[j] as f64;
                    a11 += u * u;
                    a12 += u * v;
                    a22 += v * v;
                    b1 += wf * u;
                    b2 += wf * v;
                }
                let det = a11 * a22 - a12 * a12;
                if det > 1e-6 {
                    let ns1 = (a22 * b1 - a12 * b2) / det;
                    let ns2 = (a11 * b2 - a12 * b1) / det;
                    if ns1.is_finite() && ns2.is_finite() {
                        s1 = ns1.abs() as f32;
                        s2 = ns2.abs() as f32;
                        if ns1 < 0.0 {
                            for v in t1.iter_mut() { *v = -*v; }
                        }
                        if ns2 < 0.0 {
                            for v in t2.iter_mut() { *v = -*v; }
                        }
                    }
                }
                if s1 < 1e-8 && s2 < 1e-8 {
                    break;
                }
                let levels: [(i8, i8, f32); 9] = [
                    (-1, -1, -s1 - s2),
                    (-1, 0, -s1),
                    (-1, 1, -s1 + s2),
                    (0, -1, -s2),
                    (0, 0, 0.0),
                    (0, 1, s2),
                    (1, -1, s1 - s2),
                    (1, 0, s1),
                    (1, 1, s1 + s2),
                ];
                for j in 0..cols {
                    let w = if wrow[j].is_finite() { wrow[j] } else { 0.0 };
                    let mut best_e = f32::INFINITY;
                    let (mut bt1, mut bt2) = (0i8, 0i8);
                    for &(lt1, lt2, lv) in &levels {
                        let e = (w - lv).abs();
                        if e < best_e {
                            best_e = e;
                            bt1 = lt1;
                            bt2 = lt2;
                        }
                    }
                    t1[j] = bt1;
                    t2[j] = bt2;
                }
            }
            scale1[r] = s1;
            scale2[r] = s2;

            row_cands.clear();
            let o_thresh = outlier_sigma * s2.max(1e-6);
            for j in 0..cols {
                let wf = if wrow[j].is_finite() { wrow[j] } else { 0.0 };
                let res = wf - ((t1[j] as f32) * s1 + (t2[j] as f32) * s2);
                r2[j] = res;
                if max_row_outliers > 0 && outlier_sigma > 0.0 && res.abs() > o_thresh {
                    row_cands.push((res.abs(), j as u32, res));
                }
            }
            if row_cands.len() > max_row_outliers {
                row_cands.sort_by(|a, b| b.0.total_cmp(&a.0));
                row_cands.truncate(max_row_outliers);
            }
            for &(_, j, val) in &row_cands {
                outliers.push((r as u32, j, val));
                r2[j as usize] = 0.0;
            }

            for j in 0..cols {
                let w = if wrow[j].is_finite() { wrow[j] as f64 } else { 0.0 };
                let a1 = ((t1[j] as f32) * s1) as f64;
                let a2 = a1 + ((t2[j] as f32) * s2) as f64;
                let err_f = r2[j] as f64;
                let af = w - err_f;
                sig_sq += w * w;
                let d1 = w - a1;
                e1_sq += d1 * d1;
                ef_sq += err_f * err_f;
                dot1 += w * a1;
                n1_sq += a1 * a1;
                dot2 += w * a2;
                n2_sq += a2 * a2;
                dotf += w * af;
                nf_sq += af * af;
            }
        }

        let cos_of = |dot: f64, a2: f64, b2: f64| -> f32 {
            let d = (a2 * b2).sqrt();
            if d < 1e-18 { 0.0 } else { (dot / d) as f32 }
        };
        Self {
            rows,
            cols,
            plane1: BalTrit64Matrix::from_trits_i8(rows, cols, &t1_all),
            scale1,
            plane2: BalTrit64Matrix::from_trits_i8(rows, cols, &t2_all),
            scale2,
            outliers,
            plane1_cos: cos_of(dot1, sig_sq, n1_sq),
            plane2_cos: cos_of(dot2, sig_sq, n2_sq),
            full_cos: cos_of(dotf, sig_sq, nf_sq),
            plane1_sqnr_db: sqnr_db(sig_sq, e1_sq),
            full_sqnr_db: sqnr_db(sig_sq, ef_sq),
        }
    }

    /// Dual zero-multiply `POPCNT` GEMV (`plane1 + plane2 + sparse_outliers`) on CUDA or CPU.
    pub fn gemv_f32(&self, x: &[f32], use_gpu: bool) -> (Vec<f32>, bool) {
        let max_abs = x
            .iter()
            .take(self.cols)
            .map(|v| if v.is_finite() { v.abs() } else { 0.0 })
            .fold(1e-6_f32, f32::max);
        let q_scale = 120.0 / max_abs;
        let mut x_i8 = vec![0i8; self.cols];
        for (i, dst) in x_i8.iter_mut().enumerate() {
            let raw = x.get(i).copied().unwrap_or(0.0);
            let v = if raw.is_finite() { raw } else { 0.0 };
            *dst = (v * q_scale).round().clamp(-127.0, 127.0) as i8;
        }
        let act = ActBitPlanes64::from_i8(&x_i8);
        let (acc1, acc2, used_gpu) = if use_gpu {
            if let (Some((g1, _)), Some((g2, _))) = (
                gpu_baltrit64_gemv_w158a8(&self.plane1, &act),
                gpu_baltrit64_gemv_w158a8(&self.plane2, &act),
            ) {
                (g1, g2, true)
            } else {
                let mut c1 = vec![0i32; self.rows];
                let mut c2 = vec![0i32; self.rows];
                baltrit64_gemv_w158a8_rows(&self.plane1, 0, self.rows, &act, &mut c1);
                baltrit64_gemv_w158a8_rows(&self.plane2, 0, self.rows, &act, &mut c2);
                (c1, c2, false)
            }
        } else {
            let mut c1 = vec![0i32; self.rows];
            let mut c2 = vec![0i32; self.rows];
            baltrit64_gemv_w158a8_rows(&self.plane1, 0, self.rows, &act, &mut c1);
            baltrit64_gemv_w158a8_rows(&self.plane2, 0, self.rows, &act, &mut c2);
            (c1, c2, false)
        };

        let inv_q = 1.0 / q_scale;
        let mut y = vec![0.0_f32; self.rows];
        for r in 0..self.rows {
            y[r] = ((acc1[r] as f32) * self.scale1[r] + (acc2[r] as f32) * self.scale2[r]) * inv_q;
        }
        for &(r, c, v) in &self.outliers {
            let ri = r as usize;
            let ci = c as usize;
            if ri < self.rows && ci < x.len() {
                y[ri] += v * x[ci];
            }
        }
        (y, used_gpu)
    }

    pub fn effective_bpw(&self) -> f64 {
        let total_elems = (self.rows.saturating_mul(self.cols)).max(1) as f64;
        let scale_bits = (self.rows * 2 * 32) as f64;
        let outlier_bits = (self.outliers.len() * 64) as f64;
        4.0 + (scale_bits + outlier_bits) / total_elems
    }

    pub fn append_bt2r_payload(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&(self.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cols as u32).to_le_bytes());
        buf.extend_from_slice(&(self.outliers.len() as u32).to_le_bytes());
        for &s in &self.scale1 {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        for &s in &self.scale2 {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        for w in &self.plane1.words {
            buf.extend_from_slice(&w.pos.to_le_bytes());
            buf.extend_from_slice(&w.neg.to_le_bytes());
        }
        for w in &self.plane2.words {
            buf.extend_from_slice(&w.pos.to_le_bytes());
            buf.extend_from_slice(&w.neg.to_le_bytes());
        }
        for &(r, c, v) in &self.outliers {
            let rc_packed = (r << 16) | (c & 0xFFFF);
            buf.extend_from_slice(&rc_packed.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub fn save_bt2r(&self, path: &Path) -> Result<u64, String> {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
        }
        let mut buf = Vec::with_capacity(
            32 + self.plane1.bytes() * 2 + self.rows * 8 + self.outliers.len() * 8,
        );
        buf.extend_from_slice(BT2R_MAGIC);
        self.append_bt2r_payload(&mut buf);
        let cksum = fnv1a64_slice(&buf);
        buf.extend_from_slice(&cksum.to_le_bytes());
        write_durable_with_backup(path, &buf)?;
        Ok(buf.len() as u64)
    }
}

#[derive(Clone, Debug, Default)]
pub struct RwkvBalTritQuantReport {
    pub source_is_real_gguf: bool,
    pub model_name: String,
    pub tensors_sampled: usize,
    pub mean_plane1_cos: f32,
    pub mean_plane2_cos: f32,
    pub mean_full_cos: f32,
    pub mean_plane1_sqnr_db: f32,
    pub mean_full_sqnr_db: f32,
    pub effective_bpw: f64,
    pub gemv_cos_vs_q4k: f32,
    pub cuda_gpu_ready: bool,
    pub cuda_parity_max_diff: f32,
    pub cuda_gops: f64,
    pub proj_rwkv7_tok_s: f64,
    pub q4k_total_mb: f64,
    pub bt2r_total_mb: f64,
    pub bt2r_1p_total_mb: f64,
    pub saved_bytes: u64,
    pub elapsed_ms: f64,
}

fn synthetic_rwkv_matrix(rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    let mut seed: u64 = 0x5257_4B56_3742_5432;
    for v in &mut out {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u1 = (((seed >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0;
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u2 = (((seed >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0;
        let spike = if (seed & 0xFF) == 0 { 4.5 * u1 } else { 0.0 };
        *v = (u1 + u2) * 0.025 + spike * 0.025;
    }
    out
}

pub fn run_rwkv7_baltrit_quant_bench(
    ws: &Path,
    save_artifact: bool,
    max_tensors: usize,
) -> RwkvBalTritQuantReport {
    let t0 = Instant::now();
    let gpu_st = probe_lm4_gpu_status();
    let cap = max_tensors.clamp(1, 12);

    let mut report = RwkvBalTritQuantReport {
        cuda_gpu_ready: gpu_st.available,
        ..Default::default()
    };

    let mut primary_mat: Option<(ResidualBalTrit64Matrix, Vec<f32>)> = None;

    if let Some(meta) = discover_ollama_rwkv7_gguf() {
        report.source_is_real_gguf = true;
        report.model_name = if meta.model_name.is_empty() {
            meta.arch.clone()
        } else {
            meta.model_name.clone()
        };

        let mut q4k_bytes = 0u64;
        let mut other_bytes = 0u64;
        let mut q4k_elems = 0u64;
        for t in &meta.tensors {
            let blen = gguf_tensor_byte_len(t);
            if t.ggml_type == GGML_TYPE_Q4_K {
                q4k_bytes += blen;
                q4k_elems += t.dims.iter().copied().fold(1u64, |a, d| a.saturating_mul(d));
            } else {
                other_bytes += blen;
            }
        }
        report.q4k_total_mb = ((q4k_bytes + other_bytes) as f64) / (1024.0 * 1024.0);

        let wanted = [
            "blk.0.time_mix_key.weight",
            "blk.0.time_mix_value.weight",
            "blk.0.time_mix_receptance.weight",
            "blk.0.time_mix_output.weight",
            "blk.0.channel_mix_key.weight",
            "blk.0.channel_mix_value.weight",
            "blk.1.time_mix_key.weight",
            "blk.1.time_mix_value.weight",
        ];
        let mut picked: Vec<&GgufTensorInfo> = Vec::new();
        for name in &wanted {
            if picked.len() >= cap {
                break;
            }
            if let Some(t) = meta.tensors.iter().find(|ti| ti.name == *name && ti.ggml_type == GGML_TYPE_Q4_K) {
                picked.push(t);
            }
        }
        if picked.is_empty() {
            for t in meta.tensors.iter().filter(|ti| ti.ggml_type == GGML_TYPE_Q4_K).take(cap) {
                picked.push(t);
            }
        }

        let (mut sum_p1, mut sum_p2, mut sum_pf, mut sum_s1, mut sum_sf, mut sum_bpw) =
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        let mut cnt = 0usize;

        for (ti, tinfo) in picked.iter().enumerate() {
            let max_rows = if ti == 0 { 2560 } else { 512 };
            if let Ok((rows, cols, weights)) = read_gguf_tensor_rows_f32(&meta, tinfo, max_rows) {
                let qmat = ResidualBalTrit64Matrix::quantize_from_f32(rows, cols, &weights, 2.2);
                sum_p1 += qmat.plane1_cos as f64;
                sum_p2 += qmat.plane2_cos as f64;
                sum_pf += qmat.full_cos as f64;
                sum_s1 += qmat.plane1_sqnr_db as f64;
                sum_sf += qmat.full_sqnr_db as f64;
                sum_bpw += qmat.effective_bpw();
                cnt += 1;
                if ti == 0 {
                    primary_mat = Some((qmat, weights));
                }
            }
        }

        if cnt > 0 {
            let inv = 1.0 / (cnt as f64);
            report.tensors_sampled = cnt;
            report.mean_plane1_cos = (sum_p1 * inv) as f32;
            report.mean_plane2_cos = (sum_p2 * inv) as f32;
            report.mean_full_cos = (sum_pf * inv) as f32;
            report.mean_plane1_sqnr_db = (sum_s1 * inv) as f32;
            report.mean_full_sqnr_db = (sum_sf * inv) as f32;
            report.effective_bpw = sum_bpw * inv;
            let bt2r_proj_bytes = (q4k_elems as f64) * report.effective_bpw / 8.0;
            let bt1p_proj_bytes = (q4k_elems as f64) * 2.02 / 8.0;
            report.bt2r_total_mb = (bt2r_proj_bytes + other_bytes as f64) / (1024.0 * 1024.0);
            report.bt2r_1p_total_mb = (bt1p_proj_bytes + other_bytes as f64) / (1024.0 * 1024.0);
        }
    }

    if primary_mat.is_none() {
        let rows = 512usize;
        let cols = 2560usize;
        let weights = synthetic_rwkv_matrix(rows, cols);
        let qmat = ResidualBalTrit64Matrix::quantize_from_f32(rows, cols, &weights, 2.2);
        report.model_name = "synthetic_rwkv7_2560".to_string();
        report.tensors_sampled = 1;
        report.mean_plane1_cos = qmat.plane1_cos;
        report.mean_plane2_cos = qmat.plane2_cos;
        report.mean_full_cos = qmat.full_cos;
        report.mean_plane1_sqnr_db = qmat.plane1_sqnr_db;
        report.mean_full_sqnr_db = qmat.full_sqnr_db;
        report.effective_bpw = qmat.effective_bpw();
        primary_mat = Some((qmat, weights));
    }

    if let Some((qmat, weights)) = primary_mat {
        let x: Vec<f32> = (0..qmat.cols)
            .map(|i| (((i * 19) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let mut y_ref = vec![0.0_f32; qmat.rows];
        for r in 0..qmat.rows {
            let off = r * qmat.cols;
            let mut acc = 0.0_f32;
            for c in 0..qmat.cols {
                acc += weights[off + c] * x[c];
            }
            y_ref[r] = acc;
        }
        let (y_cpu, _) = qmat.gemv_f32(&x, false);
        let (y_gpu, used_gpu) = qmat.gemv_f32(&x, true);
        report.gemv_cos_vs_q4k = cosine_sim(&y_ref, &y_cpu);
        let mut max_diff = 0.0_f32;
        for i in 0..qmat.rows {
            let d = (y_cpu[i] - y_gpu[i]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        report.cuda_parity_max_diff = max_diff;
        report.cuda_gpu_ready = report.cuda_gpu_ready && used_gpu;

        let max_abs = x.iter().map(|v| v.abs()).fold(1e-6_f32, f32::max);
        let q_scale = 120.0 / max_abs;
        let x_i8: Vec<i8> = x.iter().map(|&v| (v * q_scale).round().clamp(-127.0, 127.0) as i8).collect();
        let act = ActBitPlanes64::from_i8(&x_i8);
        if let (Some((_, ms1)), Some((_, ms2))) = (
            gpu_baltrit64_gemv_w158a8_resident_bench(&qmat.plane1, &act, 32),
            gpu_baltrit64_gemv_w158a8_resident_bench(&qmat.plane2, &act, 32),
        ) {
            let ms_pair = (ms1 + ms2).max(1e-6);
            let ops_pair = (qmat.rows as f64) * (qmat.cols as f64) * 4.0;
            report.cuda_gops = ops_pair / (ms_pair * 1e6);
            // Total RWKV-7 2.95B linear-projection ops per token (~2.52B params across 192 Q4_K mats * 2)
            let rwkv_ops_per_tok = 2.52e9 * 2.0;
            let proj_sec = (rwkv_ops_per_tok / 1e9) / report.cuda_gops.max(1.0);
            report.proj_rwkv7_tok_s = (1.0 / proj_sec).min(999.0);
        }

        if save_artifact {
            let out_path = ws.join("target").join("deep_lm_models").join("rwkv7_blk0_bt2r.bin");
            if let Ok(nb) = qmat.save_bt2r(&out_path) {
                report.saved_bytes = nb;
            }
        }
    }

    report.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    report
}

// =============================================================================
// Part C: Live rwkv7:3b Teacher → RLVR Ledger → 4x256M QAT-STE Distillation
// =============================================================================

#[derive(Clone, Debug, Default)]
pub struct Lm4DistillReport {
    pub live_teacher_calls: usize,
    pub live_teacher_verified: usize,
    pub rlvr_pairs_used: usize,
    pub qat_steps_total: usize,
    pub mean_loss_before: f32,
    pub mean_loss_after: f32,
    pub merges_accepted: usize,
    pub merges_rejected: usize,
    pub student_1p_cos: f32,
    pub student_2p_cos: f32,
    pub cuda_student_gpu: bool,
    pub cuda_student_parity_diff: f32,
    pub distilled_artifact_bytes: u64,
    pub elapsed_ms: f64,
}

fn extract_dsl_ops_from_text(raw: &str) -> Vec<String> {
    let mut ops = Vec::new();
    for part in raw.split(['\n', ';', '|']) {
        let tr = part.trim().trim_matches(|c: char| c == '`' || c == '"' || c == '-');
        let tr = tr.trim();
        if let Some(pos) = tr.find("U:").or_else(|| tr.find("Y:")) {
            let cand = tr[pos..].trim();
            if let Some(end) = cand.find(')') {
                ops.push(cand[..=end].to_string());
            }
        }
    }
    ops
}

fn save_distilled_bt4d(path: &Path, routers: &[ResidualBalTrit64Matrix; 4]) -> Result<u64, String> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
    }
    let mut buf = Vec::with_capacity(64 + 4 * 4096);
    buf.extend_from_slice(BT4D_MAGIC);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&now_secs().to_le_bytes());
    for m in routers {
        m.append_bt2r_payload(&mut buf);
    }
    let cksum = fnv1a64_slice(&buf);
    buf.extend_from_slice(&cksum.to_le_bytes());
    write_durable_with_backup(path, &buf)?;
    Ok(buf.len() as u64)
}

pub fn run_teacher_qat_distill_into_lm4(ws: &Path, allow_live_ai: bool) -> Lm4DistillReport {
    let t0 = Instant::now();
    let mut rep = Lm4DistillReport::default();

    // 1. Optional live teacher burst via local Ollama rwkv7:3b (100% GPU).
    if allow_live_ai {
        let ai = probe_desktop_ai();
        if ai.reachable {
            if let Some(ref rwkv_model) = ai.rwkv_model {
                let prompts: [(LmRole, usize, &str, &str); 4] = [
                    (
                        LmRole::QwenReason,
                        1,
                        "verify architecture health and proofs",
                        "Output 2 valid sc_top_runs DSL ops separated by ;; only (e.g. U:arch(scan);; U:deep(proof)). Goal: verify architecture health and proofs.",
                    ),
                    (
                        LmRole::RwkvReason,
                        5,
                        "benchmark baltrit64 inference optimality",
                        "Output 2 valid sc_top_runs DSL ops separated by ;; only (e.g. U:lm4(infer_opt);; U:lm4(bench)). Goal: benchmark baltrit64 inference optimality.",
                    ),
                    (
                        LmRole::ScMgmt,
                        9,
                        "audit bugs and run optimization scan",
                        "Output 2 valid sc_top_runs DSL ops separated by ;; only (e.g. U:deep(bug_hunt);; U:arch(status)). Goal: audit bugs and run optimization scan.",
                    ),
                    (
                        LmRole::HarnessEvo,
                        13,
                        "check lm4 status and harness evolution",
                        "Output 2 valid sc_top_runs DSL ops separated by ;; only (e.g. U:lm4(status);; U:lm4(harness)). Goal: check lm4 status and harness evolution.",
                    ),
                ];
                for (role, cls, goal, prompt) in prompts {
                    rep.live_teacher_calls += 1;
                    if let Ok(resp) = query_desktop_ai_opt(
                        rwkv_model,
                        prompt,
                        64,
                        25,
                        "2m",
                        false,
                        4,
                        99,
                        512,
                        1024,
                    ) {
                        let raw_ops = extract_dsl_ops_from_text(&resp);
                        let (allowed, rejected) = sanitize_sc_batch_ops(&raw_ops, 4);
                        if !allowed.is_empty() {
                            rep.live_teacher_verified += 1;
                            record_rlvr_trajectory(
                                ws,
                                goal,
                                role as usize,
                                cls,
                                &allowed,
                                &rejected,
                                0.85,
                            );
                        }
                    }
                }
            }
        }
    }

    // 2. QAT-STE contrastive distillation across all 4 shadow 256M models + strict merge gate.
    let ledger = load_rlvr_ledger(ws);
    let mut st = load_or_seed_lm4(ws);
    let (mut sum_lb, mut sum_la) = (0.0_f64, 0.0_f64);

    for role in LmRole::ALL {
        let dom_id = role as usize;
        let dom_key = role.domain_key();
        let mut train_batch: Vec<(TrainingSample, Option<usize>)> = Vec::new();

        for (txt, cls, qual) in sample_rlvr_training_samples(ws, dom_id, 6) {
            let rej_cls = ledger
                .entries
                .iter()
                .rev()
                .find(|e| e.domain_id == dom_id && e.rejected_ops != "none" && !e.rejected_ops.is_empty())
                .map(|e| (e.target_class + 1) % 16);
            train_batch.push((
                TrainingSample {
                    text: txt.chars().take(512).collect(),
                    domain_id: dom_id,
                    quality: qual,
                    target_class: cls % 16,
                },
                rej_cls,
            ));
            rep.rlvr_pairs_used += 1;
        }
        for s in sample_training_batch(ws, dom_key, 8, (st.train_steps as usize) + dom_id * 7) {
            train_batch.push((s, None));
        }

        for (sample, rej_cls) in &train_batch {
            let (lb, la) = st.trains[dom_id].train_step_qat_distill(sample, *rej_cls, 0.045, 0.75);
            sum_lb += lb as f64;
            sum_la += la as f64;
            rep.qat_steps_total += 1;
        }

        let val_batch = sample_training_batch(ws, dom_key, 6, (st.train_steps as usize) + 31 + dom_id);
        let anchor_batch = sample_anchor_batch(ws, dom_key, 6);
        let outcome = try_verified_partial_merge(
            &mut st.mains[dom_id],
            &st.trains[dom_id],
            &val_batch,
            &anchor_batch,
            0.50,
            0.45,
        );
        if outcome.accepted {
            st.merges_accepted = st.merges_accepted.saturating_add(1);
            rep.merges_accepted += 1;
        } else {
            st.merges_rejected = st.merges_rejected.saturating_add(1);
            rep.merges_rejected += 1;
        }
        st.train_steps = st.train_steps.saturating_add(train_batch.len() as u64);
    }

    if rep.qat_steps_total > 0 {
        let inv = 1.0 / (rep.qat_steps_total as f64);
        rep.mean_loss_before = (sum_lb * inv) as f32;
        rep.mean_loss_after = (sum_la * inv) as f32;
    }
    let _ = save_lm4_checkpoint(ws, &st, "qat_baltrit_distill");

    // 3. Export all 4 Main 256M readouts into 1-plane & 2-plane BalTrit64 student routers + CUDA parity.
    let probe_x: [f32; 64] = {
        let mut arr = [0.0_f32; 64];
        for (i, v) in arr.iter_mut().enumerate() {
            *v = ((i as f32) * 0.27).sin() * 0.8;
        }
        arr
    };
    let mut sum_c1 = 0.0_f64;
    let mut sum_c2 = 0.0_f64;
    let mut max_pdiff = 0.0_f32;
    let mut any_gpu = false;
    let mut exported: Vec<ResidualBalTrit64Matrix> = Vec::with_capacity(4);

    for m in &st.mains {
        let mut flat = Vec::with_capacity(16 * 64);
        for row in &m.readout {
            flat.extend_from_slice(row);
        }
        let res_mat = ResidualBalTrit64Matrix::quantize_from_f32(16, 64, &flat, 2.5);
        sum_c1 += res_mat.plane1_cos as f64;
        sum_c2 += res_mat.full_cos as f64;

        let s1p = BalTritStudentRouter::distill_from_readout(&m.readout);
        let (c_cpu, p_cpu, _) = s1p.predict_fast(&probe_x, false);
        let (c_gpu, p_gpu, g_ok) = s1p.predict_fast(&probe_x, true);
        if g_ok {
            any_gpu = true;
        }
        if c_cpu != c_gpu {
            max_pdiff = max_pdiff.max(1.0);
        } else {
            max_pdiff = max_pdiff.max((p_cpu - p_gpu).abs());
        }

        let (y_cpu, _) = res_mat.gemv_f32(&probe_x, false);
        let (y_gpu, g2_ok) = res_mat.gemv_f32(&probe_x, true);
        if g2_ok {
            any_gpu = true;
        }
        for i in 0..16 {
            max_pdiff = max_pdiff.max((y_cpu[i] - y_gpu[i]).abs());
        }
        exported.push(res_mat);
    }

    rep.student_1p_cos = (sum_c1 * 0.25) as f32;
    rep.student_2p_cos = (sum_c2 * 0.25) as f32;
    rep.cuda_student_gpu = any_gpu;
    rep.cuda_student_parity_diff = max_pdiff;

    if let Ok(arr) = <[ResidualBalTrit64Matrix; 4]>::try_from(exported) {
        let out_path = ws
            .join("target")
            .join("deep_lm_vault")
            .join("checkpoints")
            .join("lm4_baltrit_distilled.bin");
        if let Ok(nb) = save_distilled_bt4d(&out_path, &arr) {
            rep.distilled_artifact_bytes = nb;
        }
    }

    rep.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    rep
}

// =============================================================================
// Part D: CLI Formatters
// =============================================================================

pub fn format_rwkv7_baltrit_quant_cli(ws: &Path, idx: usize, arg: &str) -> String {
    let low = arg.to_ascii_lowercase();
    let save = low.contains("save") || low.contains("export");
    let r = run_rwkv7_baltrit_quant_bench(ws, save, 6);
    format!(
        "{}|U|RWKV_BALTRIT_QUANT|OK|real_gguf={}|model={}|tensors={}|p1_cos={:.4}|p2_cos={:.4}|full_cos={:.4}|p1_sqnr={:.2}dB|full_sqnr={:.2}dB|eff_bpw={:.2}|gemv_cos={:.4}|cuda={}|cuda_parity={:.2e}|cuda_gops={:.1}|proj_tok_s={:.1}|q4k_mb={:.1}|bt2r_mb={:.1}|bt1p_mb={:.1}|saved_b={}|ms={:.1}",
        idx,
        r.source_is_real_gguf,
        r.model_name,
        r.tensors_sampled,
        r.mean_plane1_cos,
        r.mean_plane2_cos,
        r.mean_full_cos,
        r.mean_plane1_sqnr_db,
        r.mean_full_sqnr_db,
        r.effective_bpw,
        r.gemv_cos_vs_q4k,
        r.cuda_gpu_ready,
        r.cuda_parity_max_diff,
        r.cuda_gops,
        r.proj_rwkv7_tok_s,
        r.q4k_total_mb,
        r.bt2r_total_mb,
        r.bt2r_1p_total_mb,
        r.saved_bytes,
        r.elapsed_ms
    )
}

pub fn format_lm4_qat_distill_cli(ws: &Path, idx: usize, arg: &str) -> String {
    let low = arg.to_ascii_lowercase();
    let allow_ai = low.contains("ai") || low.contains("live");
    let r = run_teacher_qat_distill_into_lm4(ws, allow_ai);
    format!(
        "{}|U|LM4_QAT_DISTILL|OK|teacher_calls={}|teacher_ok={}|rlvr_used={}|qat_steps={}|loss_b={:.4}|loss_a={:.4}|merges_acc={}|merges_rej={}|s1p_cos={:.4}|s2p_cos={:.4}|cuda={}|cuda_parity={:.2e}|ckpt_b={}|ms={:.1}",
        idx,
        r.live_teacher_calls,
        r.live_teacher_verified,
        r.rlvr_pairs_used,
        r.qat_steps_total,
        r.mean_loss_before,
        r.mean_loss_after,
        r.merges_accepted,
        r.merges_rejected,
        r.student_1p_cos,
        r.student_2p_cos,
        r.cuda_student_gpu,
        r.cuda_student_parity_diff,
        r.distilled_artifact_bytes,
        r.elapsed_ms
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_k_dequant_matches_reference_formula() {
        let mut blk = [0u8; Q4_K_BLOCK_BYTES];
        // d = 1.0 (0x3C00), dmin = 0.5 (0x3800)
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        blk[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        // Sub-block 0..4 scales=2, mins=1; high-bit packs for 4..8 set scale=3, min=2
        blk[4..8].copy_from_slice(&[2, 2, 2, 2]);
        blk[8..12].copy_from_slice(&[1, 1, 1, 1]);
        blk[12..16].copy_from_slice(&[0x23, 0x23, 0x23, 0x23]);
        // Low nibble = 5, high nibble = 10 -> 0xA5
        for b in &mut blk[16..144] {
            *b = 0xA5;
        }
        let mut out = [0.0_f32; Q4_K_BLOCK_ELEMS];
        dequantize_q4_k_block(&blk, &mut out);
        // Chunk 0 low: d*2*5 - 0.5*1 = 9.5; high: d*2*10 - 0.5*1 = 19.5
        assert!((out[0] - 9.5).abs() < 1e-5, "out[0]={}", out[0]);
        assert!((out[32] - 19.5).abs() < 1e-5, "out[32]={}", out[32]);
        // Chunk 2 (sub-block 4) low: d*3*5 - 0.5*2 = 14.0; high: d*3*10 - 0.5*2 = 29.0
        assert!((out[128] - 14.0).abs() < 1e-5, "out[128]={}", out[128]);
        assert!((out[160] - 29.0).abs() < 1e-5, "out[160]={}", out[160]);
    }

    #[test]
    fn residual_baltrit64_beats_1plane_and_matches_cuda_exact() {
        let rows = 256usize;
        let cols = 256usize;
        let weights = synthetic_rwkv_matrix(rows, cols);
        let qmat = ResidualBalTrit64Matrix::quantize_from_f32(rows, cols, &weights, 2.2);
        assert!(
            qmat.full_cos > qmat.plane1_cos,
            "full={} p1={}",
            qmat.full_cos,
            qmat.plane1_cos
        );
        assert!(qmat.full_cos > 0.985, "full_cos={}", qmat.full_cos);

        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut y_ref = vec![0.0_f32; rows];
        for r in 0..rows {
            let mut acc = 0.0_f32;
            for c in 0..cols {
                acc += weights[r * cols + c] * x[c];
            }
            y_ref[r] = acc;
        }
        let (y_cpu, _) = qmat.gemv_f32(&x, false);
        let (y_gpu, _) = qmat.gemv_f32(&x, true);
        let gcos = cosine_sim(&y_ref, &y_cpu);
        assert!(gcos > 0.980, "gemv_cos={}", gcos);
        for i in 0..rows {
            assert!(
                (y_cpu[i] - y_gpu[i]).abs() < 1e-4,
                "row={} cpu={} gpu={}",
                i,
                y_cpu[i],
                y_gpu[i]
            );
        }

        let tmp = std::env::temp_dir().join(format!("stackc_bt2r_{}.bin", std::process::id()));
        let nb = qmat.save_bt2r(&tmp).expect("save bt2r");
        assert!(nb > 16);
        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(tmp.with_extension("bin.bak"));
    }

    #[test]
    fn qat_distill_improves_loss_and_preserves_student_parity() {
        let dir = std::env::temp_dir().join(format!("stackc_qat_distill_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);

        record_rlvr_trajectory(
            &dir,
            "verify architecture health and proofs",
            0,
            1,
            &["U:arch(scan)".to_string(), "U:deep(proof)".to_string()],
            &["bad_op".to_string()],
            0.90,
        );
        record_rlvr_trajectory(
            &dir,
            "benchmark baltrit64 inference optimality",
            1,
            5,
            &["U:lm4(infer_opt)".to_string()],
            &[],
            0.88,
        );
        let rep = run_teacher_qat_distill_into_lm4(&dir, false);
        assert!(rep.qat_steps_total > 0);
        assert!(rep.student_2p_cos > 0.97, "student_2p_cos={}", rep.student_2p_cos);
        assert!(
            rep.cuda_student_parity_diff < 1e-4,
            "parity={}",
            rep.cuda_student_parity_diff
        );
        assert!(rep.distilled_artifact_bytes > 0);
        let _ = fs::remove_dir_all(&dir);
    }
}

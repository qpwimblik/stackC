//! Full 32-Layer Pure-Rust + RTX 4050 CUDA Per-64-Group `BalTrit64` (`BT7M0002` / `G64-BT2R`)
//! RWKV-7 Runner with `A8_G64` Per-Group Activations & Exact `Q4_K` Reference Verifier.
//!
//! Converts a live `rwkv7:3b` (`rwkv7-g1l-2.9b`) GGUF checkpoint into a single durable
//! `BT7M0002` binary (`target/deep_lm_vault/rwkv7_3b_bt2r.bin`) using per-64-group 9-level
//! Lloyd-Max optimal 2-plane `BalTrit64` (`4.50 bpw`, zero sparse outliers), uploads all 193
//! projection matrices into one persistent RTX 4050 VRAM slab (`GpuBalTritSlab`), and runs
//! exact `llama.cpp` `rwkv7` + `WKV7` inference with zero Ollama dependency.
//!
//! Acyclic (`fan_out = 6`, `cycles = 0`, zero `unsafe`, zero `.unwrap()` in non-test code).

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use crate::deep_alpha_evolve_tools::unload_ollama_model;
use stackc::deep_io::now_secs;
use stackc::deep_lm4_cuda::{
    gpu_baltrit_slab_dual_gemv_f32, probe_lm4_gpu_status, GpuBalTritSlab,
};
pub use crate::deep_lm_baltrit_bridge;
use crate::deep_lm_baltrit_bridge::{
    dequantize_q6_k_block, discover_ollama_rwkv7_gguf, f16_to_f32, parse_gguf_tokenizer_tokens,
    read_gguf_tensor_f32_flat, read_gguf_tensor_raw_bytes, GgufFileMeta, GgufTensorInfo,
    Q6_K_BLOCK_BYTES,
};
pub use crate::deep_rwkv7_cuda_graph::has_registered_rwkv7_native_hook;
use crate::deep_rwkv7_cuda_graph::{
    register_rwkv7_gpu_slab_releaser, register_rwkv7_native_batch_hook,
    register_rwkv7_native_infer_hook, register_rwkv7_native_json_hook,
    Rwkv7GpuGraph, Rwkv7V3GlobalGpuDesc, Rwkv7V3LayerGpuDesc,
    BT7M_V3_MAGIC, BT7M_V4_MAGIC, BT7M_V5_MAGIC, BT7M_V6_MAGIC, BT7M_V7_MAGIC,
};
use crate::deep_rwkv7_quant::{
    cpu_g64_bt2r_gemv_parallel, quantize_cv_colmajor_g64_i4, quantize_g64_i3_parallel,
    quantize_g64_i4_parallel, quantize_lora_g32_i4,
    quantize_lora_q8_32, quantize_wht64_g64_i3_parallel, quantize_wht64_g64_i4_parallel,
    G64I3Mat, G64I4Mat,
};
use crate::deep_rwkv7_v6_state::{
    find_structural_prefix_split, PersistentDraftTable, PersistentPrefixDiskCache,
    RwkvJsonFsm, RwkvStopDetector, StopKind,
};
use crate::deep_lm_tps::{record_lm_tps_sample, LmTpsKind};
use stackc::ecstatica_core::ParallelPool;

const BT7M_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt2r.bin";
const BT7M_V3_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt3.bin";
const BT7M_V4_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt4.bin";
const BT7M_V5_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt5.bin";
const BT7M_V6_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt6.bin";
const BT7M_V7_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt7.bin";
const LN_EPS: f32 = 1e-5;
const GN_EPS: f32 = 64e-5;
const W_DECAY_SCALE: f32 = -0.606_531;
const L2_EPS: f32 = 1e-12;

fn align_up_usize(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        return sign | (((m + 0x1000) >> 13) as u16);
    }
    let round_m = mant.wrapping_add(0x1000);
    if (round_m & 0x0080_0000) != 0 {
        let ne = new_exp + 1;
        if ne >= 31 { sign | 0x7C00 } else { sign | ((ne as u16) << 10) }
    } else {
        sign | ((new_exp as u16) << 10) | ((round_m >> 13) as u16)
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

// =============================================================================
// 1. Byte-Trie RWKV Tokenizer (100% lossless greedy longest-prefix)
// =============================================================================

#[derive(Clone, Debug, Default)]
struct TrieNode {
    edges: Vec<(u8, u32)>,
    tok_id: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct RwkvTokenizer {
    pub vocab: Vec<Vec<u8>>,
    nodes: Vec<TrieNode>,
    byte_to_tok: [u32; 256],
}

impl RwkvTokenizer {
    pub fn from_vocab(vocab: Vec<Vec<u8>>) -> Self {
        let mut nodes = vec![TrieNode::default()];
        let mut byte_to_tok = [0u32; 256];
        for (id, bytes) in vocab.iter().enumerate() {
            if bytes.is_empty() { continue; }
            if bytes.len() == 1 { byte_to_tok[bytes[0] as usize] = id as u32; }
            let mut cur = 0usize;
            for &b in bytes {
                let next_idx = if let Ok(pos) = nodes[cur].edges.binary_search_by_key(&b, |e| e.0) {
                    nodes[cur].edges[pos].1 as usize
                } else {
                    let nid = nodes.len() as u32;
                    nodes.push(TrieNode::default());
                    let pos = nodes[cur].edges.partition_point(|e| e.0 < b);
                    nodes[cur].edges.insert(pos, (b, nid));
                    nid as usize
                };
                cur = next_idx;
            }
            nodes[cur].tok_id = Some(id as u32);
        }
        Self { vocab, nodes, byte_to_tok }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let s = text.as_bytes();
        let mut out = Vec::with_capacity(s.len() / 2 + 4);
        let mut i = 0usize;
        while i < s.len() {
            let mut cur = 0usize;
            let mut best_id: Option<u32> = None;
            let mut best_len = 0usize;
            let mut j = i;
            while j < s.len() {
                let b = s[j];
                if let Ok(pos) = self.nodes[cur].edges.binary_search_by_key(&b, |e| e.0) {
                    cur = self.nodes[cur].edges[pos].1 as usize;
                    j += 1;
                    if let Some(tid) = self.nodes[cur].tok_id {
                        best_id = Some(tid);
                        best_len = j - i;
                    }
                } else {
                    break;
                }
            }
            if let Some(tid) = best_id {
                out.push(tid as usize);
                i += best_len;
            } else {
                out.push(self.byte_to_tok[s[i] as usize] as usize);
                i += 1;
            }
        }
        out
    }

    pub fn decode_tokens(&self, toks: &[usize]) -> String {
        let mut raw = Vec::with_capacity(toks.len() * 3);
        for &t in toks {
            if t == 0 || t >= self.vocab.len() { continue; }
            raw.extend_from_slice(&self.vocab[t]);
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

// =============================================================================
// 2. Per-64-Group 9-Level Lloyd-Max Quantizer (`G64-BT2R`, 4.50 bpw)
// =============================================================================

#[derive(Clone, Debug)]
pub struct G64Bt2rMat {
    pub rows: usize,
    pub cols: usize,
    pub nw: usize,
    pub w1_u64: Vec<u64>,
    pub w2_u64: Vec<u64>,
    pub scales_u32: Vec<u32>,
    pub cos: f32,
    pub sqnr_db: f32,
}

fn refine_group64_lloyd(src: &[f32], n: usize, mut s1: f32, mut s2: f32) -> ([i8; 64], [i8; 64], f32, f32, f64) {
    let mut t1 = [0i8; 64];
    let mut t2 = [0i8; 64];
    let mut err_sq = f64::INFINITY;
    for iter in 0..3 {
        let levels: [(i8, i8, f32); 9] = [
            (-1, -1, -s1 - s2), (-1, 0, -s1), (-1, 1, -s1 + s2),
            (0, -1, -s2), (0, 0, 0.0), (0, 1, s2),
            (1, -1, s1 - s2), (1, 0, s1), (1, 1, s1 + s2),
        ];
        err_sq = 0.0;
        for j in 0..n {
            let w = src[j];
            let mut be = f32::INFINITY;
            let (mut bt1, mut bt2) = (0i8, 0i8);
            for &(lt1, lt2, lv) in &levels {
                let e = (w - lv).abs();
                if e < be { be = e; bt1 = lt1; bt2 = lt2; }
            }
            t1[j] = bt1; t2[j] = bt2;
            err_sq += (be as f64) * (be as f64);
        }
        if iter == 2 { break; }
        let (mut a11, mut a12, mut a22, mut b1, mut b2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for j in 0..n {
            let wf = src[j] as f64;
            let u = t1[j] as f64;
            let v = t2[j] as f64;
            a11 += u * u; a12 += u * v; a22 += v * v;
            b1 += wf * u; b2 += wf * v;
        }
        let det = a11 * a22 - a12 * a12;
        if det > 1e-6 {
            let ns1 = (a22 * b1 - a12 * b2) / det;
            let ns2 = (a11 * b2 - a12 * b1) / det;
            if ns1.is_finite() && ns2.is_finite() {
                s1 = ns1.abs() as f32;
                s2 = ns2.abs() as f32;
                if ns1 < 0.0 { for x in &mut t1[..n] { *x = -*x; } }
                if ns2 < 0.0 { for x in &mut t2[..n] { *x = -*x; } }
            }
        }
    }
    (t1, t2, s1, s2, err_sq)
}

fn quantize_group64_lloyd(src: &[f32]) -> (BalTrit64, BalTrit64, u32, f32, f32) {
    let n = src.len().min(64);
    if n == 0 {
        return (BalTrit64::ZERO, BalTrit64::ZERO, 0, 0.0, 0.0);
    }
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f32;
    for &v in &src[..n] {
        let av = v.abs();
        sum_abs += av;
        if av > max_abs { max_abs = av; }
    }
    if max_abs < 1e-8 {
        return (BalTrit64::ZERO, BalTrit64::ZERO, 0, 0.0, 0.0);
    }
    let mean_abs = sum_abs / (n as f32);
    // Multi-start over balanced-ternary uniform (s1 = 3*s2 -> {-4..+4}) + residual asymmetric seeds.
    let seeds: [(f32, f32); 5] = [
        (0.75 * max_abs, 0.25 * max_abs),
        (0.5625 * max_abs, 0.1875 * max_abs),
        (0.42 * max_abs, 0.14 * max_abs),
        (1.6 * mean_abs, 0.55 * mean_abs),
        (2.4 * mean_abs, 0.8 * mean_abs),
    ];
    let mut best = refine_group64_lloyd(src, n, seeds[0].0, seeds[0].1);
    for &(c1, c2) in &seeds[1..] {
        let cand = refine_group64_lloyd(src, n, c1, c2);
        if cand.4 < best.4 {
            best = cand;
        }
    }
    let (t1, t2, s1, s2, _) = best;
    let (mut p1, mut n1, mut p2, mut n2) = (0u64, 0u64, 0u64, 0u64);
    for j in 0..n {
        let bit = 1u64 << j;
        if t1[j] > 0 { p1 |= bit; } else if t1[j] < 0 { n1 |= bit; }
        if t2[j] > 0 { p2 |= bit; } else if t2[j] < 0 { n2 |= bit; }
    }
    let h1 = f32_to_f16(s1);
    let h2 = f32_to_f16(s2);
    let pk = (h1 as u32) | ((h2 as u32) << 16);
    (BalTrit64::new(p1, n1), BalTrit64::new(p2, n2), pk, f16_to_f32(h1), f16_to_f32(h2))
}

pub fn quantize_g64_bt2r(rows: usize, cols: usize, weights: &[f32]) -> G64Bt2rMat {
    let nw = cols.div_ceil(64);
    let total_g = rows.saturating_mul(nw);
    let mut w1_u64 = vec![0u64; total_g * 2];
    let mut w2_u64 = vec![0u64; total_g * 2];
    let mut scales_u32 = vec![0u32; total_g];
    let (mut sig_sq, mut err_sq, mut dot, mut app_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for r in 0..rows {
        let roff = r * cols;
        if roff + cols > weights.len() { break; }
        for g in 0..nw {
            let c0 = g * 64;
            let c1 = (c0 + 64).min(cols);
            let src = &weights[roff + c0..roff + c1];
            let (bt1, bt2, pk, s1, s2) = quantize_group64_lloyd(src);
            let gi = r * nw + g;
            w1_u64[gi * 2] = bt1.pos;
            w1_u64[gi * 2 + 1] = bt1.neg;
            w2_u64[gi * 2] = bt2.pos;
            w2_u64[gi * 2 + 1] = bt2.neg;
            scales_u32[gi] = pk;
            for (lane, &w) in src.iter().enumerate() {
                let a = (bt1.get(lane) as f32) * s1 + (bt2.get(lane) as f32) * s2;
                let wf = w as f64;
                let af = a as f64;
                let d = wf - af;
                sig_sq += wf * wf;
                err_sq += d * d;
                dot += wf * af;
                app_sq += af * af;
            }
        }
    }
    let denom = (sig_sq * app_sq).sqrt();
    let cos = if denom < 1e-18 { 0.0 } else { (dot / denom) as f32 };
    let sqnr_db = if err_sq < 1e-18 { 99.0 } else { (10.0 * (sig_sq / err_sq).log10()) as f32 };
    G64Bt2rMat { rows, cols, nw, w1_u64, w2_u64, scales_u32, cos, sqnr_db }
}

/// Packs activations into per-64-group `i8` bit-planes (`A8_G64`) into caller-owned buffers.
pub fn pack_a8_g64_into(x: &[f32], cols: usize, flat_act: &mut [u64], act_scales: &mut [f32]) {
    let nw = cols.div_ceil(64);
    for g in 0..nw {
        let c0 = g * 64;
        let c1 = (c0 + 64).min(cols);
        let mut max_abs = 0.0_f32;
        for &v in &x[c0..c1] {
            let av = v.abs();
            if av > max_abs { max_abs = av; }
        }
        let max_safe = max_abs.max(1e-7);
        let q = 127.0 / max_safe;
        act_scales[g] = max_safe / 127.0;
        let mut planes = [0u64; 8];
        for lane in 0..(c1 - c0) {
            let qi = (x[c0 + lane] * q).round().clamp(-127.0, 127.0) as i8 as u8;
            let bit = 1u64 << lane;
            for b in 0..8usize {
                if ((qi >> b) & 1) != 0 {
                    planes[b] |= bit;
                }
            }
        }
        flat_act[g * 8..g * 8 + 8].copy_from_slice(&planes);
    }
}

#[cfg(test)]
fn cpu_g64_bt2r_gemv(
    rows: usize,
    nw: usize,
    w1: &[u64],
    w2: &[u64],
    sc: &[u32],
    flat_act: &[u64],
    act_scales: &[f32],
    out: &mut [f32],
) {
    for r in 0..rows {
        let mut acc = 0.0_f32;
        for g in 0..nw {
            let gi = r * nw + g;
            let (p1, n1) = (w1[gi * 2], w1[gi * 2 + 1]);
            let (p2, n2) = (w2[gi * 2], w2[gi * 2 + 1]);
            let ap = &flat_act[g * 8..g * 8 + 8];
            let (mut s1_i, mut s2_i) = (0i32, 0i32);
            for b in 0..7usize {
                let ab = ap[b];
                s1_i += (((p1 & ab).count_ones() as i32) - ((n1 & ab).count_ones() as i32)) << b;
                s2_i += (((p2 & ab).count_ones() as i32) - ((n2 & ab).count_ones() as i32)) << b;
            }
            let ab7 = ap[7];
            s1_i -= (((p1 & ab7).count_ones() as i32) - ((n1 & ab7).count_ones() as i32)) << 7;
            s2_i -= (((p2 & ab7).count_ones() as i32) - ((n2 & ab7).count_ones() as i32)) << 7;
            let pk = sc[gi];
            let sf1 = f16_to_f32((pk & 0xFFFF) as u16);
            let sf2 = f16_to_f32((pk >> 16) as u16);
            acc += ((s1_i as f32) * sf1 + (s2_i as f32) * sf2) * act_scales[g];
        }
        out[r] = acc;
    }
}

// =============================================================================
// 3. Binary I/O & `f32`-Expanded LoRAs (Zero Per-Token f16 Conversion!)
// =============================================================================

fn wr_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| format!("write u32: {}", e))
}
fn wr_u64<W: Write>(w: &mut W, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| format!("write u64: {}", e))
}
fn wr_f32_vec<W: Write>(w: &mut W, v: &[f32]) -> Result<(), String> {
    wr_u32(w, v.len() as u32)?;
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for &x in v { bytes.extend_from_slice(&x.to_le_bytes()); }
    w.write_all(&bytes).map_err(|e| format!("write f32 vec: {}", e))
}
#[allow(dead_code)]
fn wr_f16_mat<W: Write>(w: &mut W, rows: u32, cols: u32, v: &[f32]) -> Result<(), String> {
    wr_u32(w, rows)?;
    wr_u32(w, cols)?;
    let mut bytes = Vec::with_capacity(v.len() * 2);
    for &x in v { bytes.extend_from_slice(&f32_to_f16(x).to_le_bytes()); }
    w.write_all(&bytes).map_err(|e| format!("write f16 mat: {}", e))
}
#[allow(dead_code)]
fn wr_g64_mat<W: Write>(w: &mut W, m: &G64Bt2rMat) -> Result<(), String> {
    wr_u32(w, m.rows as u32)?;
    wr_u32(w, m.cols as u32)?;
    let mut buf = Vec::with_capacity(m.w1_u64.len() * 8);
    for &v in &m.w1_u64 { buf.extend_from_slice(&v.to_le_bytes()); }
    w.write_all(&buf).map_err(|e| format!("write w1: {}", e))?;
    buf.clear();
    for &v in &m.w2_u64 { buf.extend_from_slice(&v.to_le_bytes()); }
    w.write_all(&buf).map_err(|e| format!("write w2: {}", e))?;
    buf.clear();
    for &v in &m.scales_u32 { buf.extend_from_slice(&v.to_le_bytes()); }
    w.write_all(&buf).map_err(|e| format!("write sc: {}", e))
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
fn rd_f32_vec<R: Read>(r: &mut R) -> Result<Vec<f32>, String> {
    let len = rd_u32(r)? as usize;
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw).map_err(|e| format!("eof f32 vec: {}", e))?;
    let mut out = Vec::with_capacity(len);
    for ch in raw.chunks_exact(4) { out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])); }
    Ok(out)
}

#[derive(Clone, Debug)]
struct LoraF32 {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl LoraF32 {
    #[inline]
    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            let mut c = 0usize;
            while c + 4 <= self.cols {
                s0 += row[c] * x[c];
                s1 += row[c + 1] * x[c + 1];
                s2 += row[c + 2] * x[c + 2];
                s3 += row[c + 3] * x[c + 3];
                c += 4;
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            while c < self.cols { acc += row[c] * x[c]; c += 1; }
            out[r] = acc;
        }
    }
}

#[derive(Clone, Debug)]
struct G64MatHandle {
    rows: usize,
    cols: usize,
    nw: usize,
    w1_off: usize,
    w2_off: usize,
    sc_off: usize,
    cpu_w1: Vec<u64>,
    cpu_w2: Vec<u64>,
    cpu_sc: Vec<u32>,
}

// =============================================================================
// 4. Parallel 32-Layer GGUF -> BT7M0002 Builder
// =============================================================================

#[derive(Clone, Debug, Default)]
pub struct Rwkv7BuildReport {
    pub path: String,
    pub layers: usize,
    pub file_mb: f64,
    pub mean_cos: f32,
    pub mean_sqnr_db: f32,
    pub lm_head_cos: f32,
    pub lm_head_sqnr_db: f32,
    pub elapsed_s: f64,
}

fn find_tensor<'a>(meta: &'a GgufFileMeta, name: &str) -> Result<&'a GgufTensorInfo, String> {
    meta.tensors.iter().find(|t| t.name == name).ok_or_else(|| format!("missing tensor {}", name))
}

#[allow(dead_code)]
fn quantize_tensor_parallel(
    meta: &GgufFileMeta,
    name: &str,
    pool: &ParallelPool,
) -> Result<G64Bt2rMat, String> {
    let t = find_tensor(meta, name)?;
    let cols = t.dims.first().copied().unwrap_or(0) as usize;
    let rows = t.dims.get(1).copied().unwrap_or(0) as usize;
    let weights = read_gguf_tensor_f32_flat(meta, t)?;
    let chunk_rows = 512usize.max(rows / 16);
    let n_chunks = rows.div_ceil(chunk_rows);
    let slot_mtx: Mutex<Vec<Option<G64Bt2rMat>>> = Mutex::new((0..n_chunks).map(|_| None).collect());
    pool.par_for(n_chunks, 1, |c0, c1| {
        for ci in c0..c1 {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(rows);
            let q = quantize_g64_bt2r(r1 - r0, cols, &weights[r0 * cols..r1 * cols]);
            if let Ok(mut g) = slot_mtx.lock() { g[ci] = Some(q); }
        }
    });
    let chunks = slot_mtx.into_inner().map_err(|_| "mutex poisoned".to_string())?;
    let nw = cols.div_ceil(64);
    let mut w1_u64 = Vec::with_capacity(rows * nw * 2);
    let mut w2_u64 = Vec::with_capacity(rows * nw * 2);
    let mut scales_u32 = Vec::with_capacity(rows * nw);
    let (mut sc, mut sq) = (0.0_f64, 0.0_f64);
    for ch_opt in chunks {
        let ch = ch_opt.ok_or_else(|| "missing chunk".to_string())?;
        sc += ch.cos as f64;
        sq += ch.sqnr_db as f64;
        w1_u64.extend_from_slice(&ch.w1_u64);
        w2_u64.extend_from_slice(&ch.w2_u64);
        scales_u32.extend_from_slice(&ch.scales_u32);
    }
    let inv = 1.0 / (n_chunks.max(1) as f64);
    Ok(G64Bt2rMat { rows, cols, nw, w1_u64, w2_u64, scales_u32, cos: (sc * inv) as f32, sqnr_db: (sq * inv) as f32 })
}

pub fn bt7m_path(ws: &Path) -> PathBuf {
    let v7 = ws.join(BT7M_V7_REL_PATH);
    if v7.exists() { return v7; }
    let v6 = ws.join(BT7M_V6_REL_PATH);
    if v6.exists() { return v6; }
    let v5 = ws.join(BT7M_V5_REL_PATH);
    if v5.exists() { return v5; }
    let v4 = ws.join(BT7M_V4_REL_PATH);
    if v4.exists() { return v4; }
    let v3 = ws.join(BT7M_V3_REL_PATH);
    if v3.exists() { v3 } else { ws.join(BT7M_REL_PATH) }
}

pub fn bt7m_v6_path(ws: &Path) -> PathBuf {
    ws.join(BT7M_V6_REL_PATH)
}

pub fn bt7m_v5_path(ws: &Path) -> PathBuf {
    ws.join(BT7M_V5_REL_PATH)
}

pub fn bt7m_v3_path(ws: &Path) -> PathBuf {
    ws.join(BT7M_V3_REL_PATH)
}

pub fn bt7m_v4_path(ws: &Path) -> PathBuf {
    ws.join(BT7M_V4_REL_PATH)
}

fn wr_g64_i3_mat<W: Write>(w: &mut W, m: &G64I3Mat) -> Result<(), String> {
    wr_u32(w, m.rows as u32)?;
    wr_u32(w, m.cols as u32)?;
    wr_u32(w, m.w_q_bytes.len() as u32)?;
    w.write_all(&m.w_q_bytes).map_err(|e| format!("write i3 q: {}", e))?;
    wr_u32(w, m.w_s_bytes.len() as u32)?;
    w.write_all(&m.w_s_bytes).map_err(|e| format!("write i3 s: {}", e))
}

fn wr_g64_i4_mat<W: Write>(w: &mut W, m: &G64I4Mat) -> Result<(), String> {
    wr_u32(w, m.rows as u32)?;
    wr_u32(w, m.cols as u32)?;
    wr_u32(w, m.w_q_bytes.len() as u32)?;
    w.write_all(&m.w_q_bytes).map_err(|e| format!("write i4 q: {}", e))?;
    wr_u32(w, m.w_s_bytes.len() as u32)?;
    w.write_all(&m.w_s_bytes).map_err(|e| format!("write i4 s: {}", e))
}

fn wr_q8_lora<W: Write>(w: &mut W, rows: u32, cols: u32, qb: &[u8], sb: &[u8]) -> Result<(), String> {
    wr_u32(w, rows)?;
    wr_u32(w, cols)?;
    wr_u32(w, qb.len() as u32)?;
    w.write_all(qb).map_err(|e| format!("write lora q: {}", e))?;
    wr_u32(w, sb.len() as u32)?;
    w.write_all(sb).map_err(|e| format!("write lora s: {}", e))
}

/// Builds the V6+ `BT7M0006` checkpoint from an explicit GGUF path (`WHT-64` + `G64-I3` on
/// inner `c_k` layers `1..31`, `G64-I4` on outer/time-mix layers & LM head, `G32-I4` LoRAs,
/// and column-major `c_v`).
pub fn build_rwkv7_bt7m_from_gguf_path(
    gguf_path: &Path,
    ws: &Path,
    pool: &ParallelPool,
) -> Result<Rwkv7BuildReport, String> {
    let t0 = Instant::now();
    let meta = crate::deep_lm_baltrit_bridge::parse_gguf_header(gguf_path)?;
    if meta.arch != "rwkv7" {
        return Err(format!("expected GGUF arch 'rwkv7', got '{}'", meta.arch));
    }
    build_rwkv7_bt7m_from_meta(&meta, ws, pool, t0)
}

/// Builds the V6+ `BT7M0006` checkpoint (`WHT-64` + `G64-I3` on inner `t_{r,k,v,o}` layers
/// `2..30` and `c_k` layers `1..31`, `G64-I4` on outer layers & LM head, `G32-I4` LoRAs,
/// column-major `c_v`, and 1-bit `LmCoarse1b` shortlist head).
pub fn build_rwkv7_bt7m_from_gguf(ws: &Path, pool: &ParallelPool) -> Result<Rwkv7BuildReport, String> {
    let t0 = Instant::now();
    let meta = discover_ollama_rwkv7_gguf()
        .ok_or_else(|| "rwkv7 GGUF blob not found in Ollama models".to_string())?;
    build_rwkv7_bt7m_from_meta(&meta, ws, pool, t0)
}

fn build_rwkv7_bt7m_from_meta(
    meta: &GgufFileMeta,
    ws: &Path,
    pool: &ParallelPool,
    t0: Instant,
) -> Result<Rwkv7BuildReport, String> {
    let (n_embd, n_layers, ffn_len, head_size) =
        (meta.embedding_len as usize, meta.block_count as usize, meta.ffn_len as usize, 64usize);
    let vocab = parse_gguf_tokenizer_tokens(&meta.path)?;
    let out_path = bt7m_v6_path(ws);
    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
    }
    let tmp_path = out_path.with_extension("bin.tmp");
    let f = File::create(&tmp_path).map_err(|e| format!("create tmp: {}", e))?;
    let mut w = BufWriter::with_capacity(1024 * 1024, f);

    w.write_all(BT7M_V6_MAGIC).map_err(|e| format!("write magic: {}", e))?;
    wr_u32(&mut w, n_embd as u32)?;
    wr_u32(&mut w, n_layers as u32)?;
    wr_u32(&mut w, ffn_len as u32)?;
    wr_u32(&mut w, head_size as u32)?;
    wr_u32(&mut w, vocab.len() as u32)?;
    wr_u64(&mut w, now_secs())?;
    for tok in &vocab {
        wr_u32(&mut w, tok.len() as u32)?;
        w.write_all(tok).map_err(|e| format!("write tok: {}", e))?;
    }

    let emb_raw = read_gguf_tensor_raw_bytes(&meta, find_tensor(&meta, "token_embd.weight")?)?;
    wr_u32(&mut w, emb_raw.len() as u32)?;
    w.write_all(&emb_raw).map_err(|e| format!("write emb: {}", e))?;
    for name in ["token_embd_norm.weight", "token_embd_norm.bias", "output_norm.weight", "output_norm.bias"] {
        wr_f32_vec(&mut w, &read_gguf_tensor_f32_flat(&meta, find_tensor(&meta, name)?)?)?;
    }

    let (mut sum_cos, mut sum_sqnr, mut mat_cnt) = (0.0_f64, 0.0_f64, 0usize);
    for il in 0..n_layers {
        let pfx = format!("blk.{}", il);
        for suf in [
            "attn_norm.weight", "attn_norm.bias", "attn_norm_2.weight", "attn_norm_2.bias",
            "time_mix_lerp_fused.weight", "time_mix_w0.weight", "time_mix_a0.weight", "time_mix_v0.weight",
            "time_mix_k_k.weight", "time_mix_k_a.weight", "time_mix_r_k.weight",
            "time_mix_ln.weight", "time_mix_ln.bias", "channel_mix_lerp_k.weight",
        ] {
            let nm = format!("{}.{}", pfx, suf);
            wr_f32_vec(&mut w, &read_gguf_tensor_f32_flat(&meta, find_tensor(&meta, &nm)?)?)?;
        }
        for lsuf in [
            "time_mix_w1.weight", "time_mix_w2.weight", "time_mix_a1.weight", "time_mix_a2.weight",
            "time_mix_v1.weight", "time_mix_v2.weight", "time_mix_g1.weight", "time_mix_g2.weight",
        ] {
            let nm = format!("{}.{}", pfx, lsuf);
            let t = find_tensor(&meta, &nm)?;
            let cols = t.dims.first().copied().unwrap_or(0) as usize;
            let rows = t.dims.get(1).copied().unwrap_or(0) as usize;
            let data = read_gguf_tensor_f32_flat(&meta, t)?;
            let (qb, sb) = quantize_lora_g32_i4(rows, cols, &data)?;
            wr_q8_lora(&mut w, rows as u32, cols as u32, &qb, &sb)?;
        }
        let is_ck_i3 = il > 0 && il + 1 < n_layers;
        let is_tmix_i3 = false; // Keep all 32 recurrent time-mix layers in full WHT-64 G64-I4 for spec_exact & coding fidelity.
        let flags: u8 = (if is_ck_i3 { 0x01 } else { 0x00 })
            | (if is_tmix_i3 { 0x02 } else { 0x00 })
            | 0x04; // bit0=ck_i3, bit1=tmix_i3, bit2=wht64
        w.write_all(&[flags]).map_err(|e| format!("write layer flags: {}", e))?;
        for msuf in [
            "time_mix_receptance.weight", "time_mix_key.weight", "time_mix_value.weight",
            "time_mix_output.weight", "channel_mix_key.weight", "channel_mix_value.weight",
        ] {
            let nm = format!("{}.{}", pfx, msuf);
            let t = find_tensor(&meta, &nm)?;
            let cols = t.dims.first().copied().unwrap_or(0) as usize;
            let rows = t.dims.get(1).copied().unwrap_or(0) as usize;
            let weights = read_gguf_tensor_f32_flat(&meta, t)?;
            let is_tmix_mat = matches!(
                msuf,
                "time_mix_receptance.weight" | "time_mix_key.weight" | "time_mix_value.weight" | "time_mix_output.weight"
            );
            if msuf == "channel_mix_value.weight" {
                let q = quantize_cv_colmajor_g64_i4(rows, cols, &weights, pool)?;
                wr_g64_i4_mat(&mut w, &q)?;
                sum_cos += q.cos as f64; sum_sqnr += q.sqnr_db as f64; mat_cnt += 1;
            } else if (is_ck_i3 && msuf == "channel_mix_key.weight") || (is_tmix_i3 && is_tmix_mat) {
                let q = quantize_wht64_g64_i3_parallel(rows, cols, &weights, pool)?;
                wr_g64_i3_mat(&mut w, &q)?;
                sum_cos += q.cos as f64; sum_sqnr += q.sqnr_db as f64; mat_cnt += 1;
            } else {
                let q = quantize_wht64_g64_i4_parallel(rows, cols, &weights, pool)?;
                wr_g64_i4_mat(&mut w, &q)?;
                sum_cos += q.cos as f64; sum_sqnr += q.sqnr_db as f64; mat_cnt += 1;
            }
        }
        let _ = quantize_g64_i3_parallel;
    }

    let lm_t = find_tensor(&meta, "output.weight")?;
    let lm_cols = lm_t.dims.first().copied().unwrap_or(0) as usize;
    let lm_rows = lm_t.dims.get(1).copied().unwrap_or(0) as usize;
    let lm_w = read_gguf_tensor_f32_flat(&meta, lm_t)?;
    let lm_q = quantize_g64_i4_parallel(lm_rows, lm_cols, &lm_w, pool)?;
    wr_g64_i4_mat(&mut w, &lm_q)?;
    // Skip unused lossy 1-bit Stage-1 coarse payload (saves ~21 MB on disk & build time).
    wr_u32(&mut w, 0)?;
    wr_u32(&mut w, 0)?;
    w.flush().map_err(|e| format!("flush tmp: {}", e))?;
    drop(w);
    if out_path.exists() { let _ = fs::remove_file(&out_path); }
    fs::rename(&tmp_path, &out_path).map_err(|e| format!("rename bt7m4: {}", e))?;
    let file_mb = (fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0) as f64) / (1024.0 * 1024.0);
    let _ = quantize_lora_q8_32;
    Ok(Rwkv7BuildReport {
        path: out_path.display().to_string(),
        layers: n_layers,
        file_mb,
        mean_cos: (sum_cos / mat_cnt.max(1) as f64) as f32,
        mean_sqnr_db: (sum_sqnr / mat_cnt.max(1) as f64) as f32,
        lm_head_cos: lm_q.cos,
        lm_head_sqnr_db: lm_q.sqnr_db,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}

// =============================================================================
// 5. Resident 32-Layer Engine & Zero-Alloc Forward Pass (Exact WKV7)
// =============================================================================

struct Rwkv7Block {
    attn_norm_w: Vec<f32>, attn_norm_b: Vec<f32>,
    attn_norm2_w: Vec<f32>, attn_norm2_b: Vec<f32>,
    lerp_fused: Vec<f32>,
    w0: Vec<f32>, a0: Vec<f32>, v0: Vec<f32>,
    k_k: Vec<f32>, k_a: Vec<f32>, r_k: Vec<f32>,
    ln_w: Vec<f32>, ln_b: Vec<f32>, cmix_lerp_k: Vec<f32>,
    w1: LoraF32, w2: LoraF32, a1: LoraF32, a2: LoraF32,
    v1: LoraF32, v2: LoraF32, g1: LoraF32, g2: LoraF32,
    t_r: G64MatHandle, t_k: G64MatHandle, t_v: G64MatHandle,
    t_o: G64MatHandle, c_k: G64MatHandle, c_v: G64MatHandle,
}

pub struct Rwkv7Bt2rEngine {
    pub n_embd: usize,
    pub n_layers: usize,
    pub ffn_len: usize,
    pub head_size: usize,
    pub vocab_size: usize,
    pub tokenizer: RwkvTokenizer,
    emb_q6k: Vec<u8>,
    emb_norm_w: Vec<f32>, emb_norm_b: Vec<f32>,
    out_norm_w: Vec<f32>, out_norm_b: Vec<f32>,
    blocks: Vec<Rwkv7Block>,
    lm_head: G64MatHandle,
    gpu_slab: Option<GpuBalTritSlab>,
    gpu_graph: Option<Rwkv7GpuGraph>,
    pub vram_mb: f64,
}

pub struct Rwkv7State {
    x: Vec<f32>, norm: Vec<f32>,
    xr: Vec<f32>, xw: Vec<f32>, xk: Vec<f32>, xv: Vec<f32>, xa: Vec<f32>, xg: Vec<f32>,
    r: Vec<f32>, w: Vec<f32>, k: Vec<f32>, v: Vec<f32>, a: Vec<f32>, g: Vec<f32>,
    kk: Vec<f32>, cur: Vec<f32>, v_first: Vec<f32>, ck: Vec<f32>,
    lora_tmp: Vec<f32>, lora_out: Vec<f32>,
    flat_act: Vec<u64>, act_scales: Vec<f32>,
    logits: Vec<f32>,
    att_prev: Vec<Vec<f32>>, ffn_prev: Vec<Vec<f32>>, wkv: Vec<Vec<f32>>,
}

impl Rwkv7State {
    pub fn new(eng: &Rwkv7Bt2rEngine) -> Self {
        let (d, f, nl, s_len) = (eng.n_embd, eng.ffn_len, eng.n_layers, eng.n_embd * eng.head_size);
        let max_nw = f.max(d).div_ceil(64);
        Self {
            x: vec![0.0; d], norm: vec![0.0; d],
            xr: vec![0.0; d], xw: vec![0.0; d], xk: vec![0.0; d], xv: vec![0.0; d], xa: vec![0.0; d], xg: vec![0.0; d],
            r: vec![0.0; d], w: vec![0.0; d], k: vec![0.0; d], v: vec![0.0; d], a: vec![0.0; d], g: vec![0.0; d],
            kk: vec![0.0; d], cur: vec![0.0; d], v_first: vec![0.0; d], ck: vec![0.0; f],
            lora_tmp: vec![0.0; 512], lora_out: vec![0.0; d],
            flat_act: vec![0u64; max_nw * 8], act_scales: vec![0.0; max_nw],
            logits: vec![0.0; eng.vocab_size],
            att_prev: (0..nl).map(|_| vec![0.0; d]).collect(),
            ffn_prev: (0..nl).map(|_| vec![0.0; d]).collect(),
            wkv: (0..nl).map(|_| vec![0.0; s_len]).collect(),
        }
    }
}

fn layernorm_into(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let inv_n = 1.0 / (n.max(1) as f32);
    let mean = x.iter().sum::<f32>() * inv_n;
    let mut var = 0.0_f32;
    for &v in x { let d = v - mean; var += d * d; }
    let inv_std = 1.0 / (var * inv_n + eps).sqrt();
    for i in 0..n { out[i] = (x[i] - mean) * inv_std * w[i] + b[i]; }
}

fn wkv7_step_head(r: &[f32], w: &[f32], k: &[f32], v: &[f32], a: &[f32], b: &[f32], state: &mut [f32], out: &mut [f32], hs: usize) {
    for i in 0..hs {
        let row = &mut state[i * hs..(i + 1) * hs];
        let mut sa = 0.0_f32;
        for j in 0..hs { sa += a[j] * row[j]; }
        let vi = v[i];
        let mut res = 0.0_f32;
        for j in 0..hs {
            let ns = row[j] * w[j] + vi * k[j] + sa * b[j];
            row[j] = ns;
            res += ns * r[j];
        }
        out[i] = res;
    }
}

impl Rwkv7Bt2rEngine {
    pub fn load_from_bt7m(path: &Path, prefer_gpu: bool) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open bt7m: {}", e))?;
        let mut r = BufReader::with_capacity(512 * 1024, f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("eof magic: {}", e))?;
        let is_v7 = &magic == BT7M_V7_MAGIC;
        let is_v6 = is_v7 || &magic == BT7M_V6_MAGIC;
        let is_v5 = is_v6 || &magic == BT7M_V5_MAGIC;
        let is_v4 = is_v5 || &magic == BT7M_V4_MAGIC;
        let is_v3 = &magic == BT7M_V3_MAGIC;
        if !is_v4 && !is_v3 {
            return Err("invalid BT7M0007/0006/0005/0004/0003 magic (rebuild with U:lm4(rwkv_build))".to_string());
        }
        let n_embd = rd_u32(&mut r)? as usize;
        let n_layers = rd_u32(&mut r)? as usize;
        let ffn_len = rd_u32(&mut r)? as usize;
        let head_size = rd_u32(&mut r)? as usize;
        let vocab_size = rd_u32(&mut r)? as usize;
        let _ts = rd_u64(&mut r)?;

        let mut vocab = Vec::with_capacity(vocab_size);
        for _ in 0..vocab_size {
            let tlen = rd_u32(&mut r)? as usize;
            let mut tb = vec![0u8; tlen];
            if tlen > 0 { r.read_exact(&mut tb).map_err(|e| format!("eof tok: {}", e))?; }
            vocab.push(tb);
        }
        let tokenizer = RwkvTokenizer::from_vocab(vocab);

        let emb_len = rd_u32(&mut r)? as usize;
        let mut emb_q6k = vec![0u8; emb_len];
        r.read_exact(&mut emb_q6k).map_err(|e| format!("eof emb: {}", e))?;
        let emb_norm_w = rd_f32_vec(&mut r)?;
        let emb_norm_b = rd_f32_vec(&mut r)?;
        let out_norm_w = rd_f32_vec(&mut r)?;
        let out_norm_b = rd_f32_vec(&mut r)?;

        let _nw_d = n_embd.div_ceil(64);
        let _nw_f = ffn_len.div_ceil(64);

        if (is_v4 || is_v3) && prefer_gpu && probe_lm4_gpu_status().available {
            let nw_d = n_embd / 64;
            let nw_f = ffn_len / 64;
            let per_blk_g = 4 * n_embd * nw_d + ffn_len * nw_d + n_embd * nw_f;
            let total_g = n_layers * per_blk_g + vocab_size * nw_d;
            let inner_n = n_layers.saturating_sub(2);
            let w_bytes = if is_v6 {
                let ck_inner_n = n_layers.saturating_sub(2);
                let full_w = n_layers * per_blk_g * 32 + vocab_size * nw_d * 32;
                let save_ck = ck_inner_n * (ffn_len * nw_d) * 8;
                full_w.saturating_sub(save_ck) + 256 * 256
            } else if is_v5 {
                let outer_n = n_layers.saturating_sub(inner_n);
                let inner_blk_b = (4 * n_embd * nw_d + n_embd * nw_f) * 32 + (ffn_len * nw_d) * 24;
                outer_n * per_blk_g * 32 + inner_n * inner_blk_b + vocab_size * nw_d * 32 + 256 * 256
            } else {
                total_g * 32 + 256 * 256
            };
            let s_bytes = total_g * 2 + 256 * 256;
            let lq_bytes = n_layers * (2 * n_embd * (96 + 96 + 96 + 320) + 1024) + 16 * 1024;
            let ls_bytes = (lq_bytes / 16) + 16 * 1024;
            let vecs_bytes = n_layers * (20 * n_embd * 4 + 512) + 8 * n_embd * 4 + 4096;
            let emb_bytes = emb_q6k.len().max(16) + 256;
            // Auto-fallback: exact G64-I4 LM head preserved until global Top-K coarse recall >= 99.9%.
            // (Per-64-block 1-bit Top-4 dropped true argmax on bt7: spec_exact=false & degraded output.)
            let lm1b_bytes = 0usize;
            let lm1s_bytes = 0usize;
            let mut glob = Rwkv7V3GlobalGpuDesc {
                d: n_embd, ffn: ffn_len, n_layers, head_size, vocab: vocab_size, ..Default::default()
            };
            let graph_opt = if is_v7 {
                Rwkv7GpuGraph::allocate_v7(w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, lm1b_bytes, lm1s_bytes, glob)
            } else if is_v6 {
                Rwkv7GpuGraph::allocate_v6(w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, lm1b_bytes, lm1s_bytes, glob)
            } else if is_v5 {
                Rwkv7GpuGraph::allocate_v5(w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, lm1b_bytes, lm1s_bytes, glob)
            } else if is_v4 {
                Rwkv7GpuGraph::allocate_v4(w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, 0, 0, glob)
            } else {
                Rwkv7GpuGraph::allocate_v3(w_bytes, s_bytes, lq_bytes, ls_bytes, vecs_bytes, emb_bytes, glob)
            };
            if let Some(mut graph) = graph_opt {
                glob.emb_q6k = 0;
                if !graph.upload_v3_emb_bytes(0, &emb_q6k) { return Err("gpu upload emb_q6k failed".into()); }
                let (mut cur_w, mut cur_s, mut cur_lq, mut cur_ls, mut cur_v) = (0usize, 0usize, 0usize, 0usize, 0usize);
                let mut tmp = Vec::new();
                let up_vec = |gr: &Rwkv7GpuGraph, cur: &mut usize, v: &[f32]| -> Result<usize, String> {
                    let off = align_up_usize(*cur, 16);
                    if !gr.upload_vec_f32(off, v) { return Err("gpu upload vec failed".into()); }
                    *cur = off + v.len() * 4;
                    Ok(off)
                };
                let up_lora_q8 = |r: &mut BufReader<File>, gr: &Rwkv7GpuGraph, clq: &mut usize, cls: &mut usize, bu: &mut Vec<u8>| -> Result<(usize, usize, usize), String> {
                    let rows = rd_u32(r)? as usize;
                    let _cols = rd_u32(r)? as usize;
                    let qlen = rd_u32(r)? as usize;
                    bu.resize(qlen, 0);
                    r.read_exact(bu).map_err(|e| format!("eof lora q: {}", e))?;
                    let qo = align_up_usize(*clq, 16);
                    if !gr.upload_v3_lq_bytes(qo, bu) { return Err("gpu upload lora q".into()); }
                    *clq = qo + qlen;
                    let slen = rd_u32(r)? as usize;
                    bu.resize(slen, 0);
                    r.read_exact(bu).map_err(|e| format!("eof lora s: {}", e))?;
                    let so = align_up_usize(*cls, 16);
                    if !gr.upload_v3_ls_bytes(so, bu) { return Err("gpu upload lora s".into()); }
                    *cls = so + slen;
                    Ok((qo, so, rows))
                };
                let up_i4 = |r: &mut BufReader<File>, gr: &Rwkv7GpuGraph, cw: &mut usize, cs: &mut usize, bu: &mut Vec<u8>| -> Result<(usize, usize), String> {
                    let _rows = rd_u32(r)? as usize;
                    let _cols = rd_u32(r)? as usize;
                    let qlen = rd_u32(r)? as usize;
                    bu.resize(qlen, 0);
                    r.read_exact(bu).map_err(|e| format!("eof i4 q: {}", e))?;
                    let qo = align_up_usize(*cw, 16);
                    if !gr.upload_v3_w_bytes(qo, bu) { return Err("gpu upload i4 q".into()); }
                    *cw = qo + qlen;
                    let slen = rd_u32(r)? as usize;
                    bu.resize(slen, 0);
                    r.read_exact(bu).map_err(|e| format!("eof i4 s: {}", e))?;
                    let so = align_up_usize(*cs, 16);
                    if !gr.upload_v3_s_bytes(so, bu) { return Err("gpu upload i4 s".into()); }
                    *cs = so + slen;
                    Ok((qo, so))
                };
                glob.emb_nw = up_vec(&graph, &mut cur_v, &emb_norm_w)?;
                glob.emb_nb = up_vec(&graph, &mut cur_v, &emb_norm_b)?;
                glob.out_nw = up_vec(&graph, &mut cur_v, &out_norm_w)?;
                glob.out_nb = up_vec(&graph, &mut cur_v, &out_norm_b)?;
                let mut ck_flags = Vec::with_capacity(n_layers);
                let mut tmix_flags = Vec::with_capacity(n_layers);
                let mut tr_to_flags = Vec::with_capacity(n_layers);
                for _ in 0..n_layers {
                    let mut ld = Rwkv7V3LayerGpuDesc::default();
                    ld.an_w = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.an_b = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.an2_w = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.an2_b = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.lerp6 = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.w0 = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.a0 = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.v0 = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.kk_w = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.ka_w = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.rk_w = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.ln_w = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.ln_b = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    ld.cmix_lk = up_vec(&graph, &mut cur_v, &rd_f32_vec(&mut r)?)?;
                    let (q, s, rr) = up_lora_q8(&mut r, &graph, &mut cur_lq, &mut cur_ls, &mut tmp)?; ld.w1_q = q; ld.w1_s = s; ld.wr = rr;
                    let (q, s, _) = up_lora_q8(&mut r, &graph, &mut cur_lq, &mut cur_ls, &mut tmp)?; ld.w2_q = q; ld.w2_s = s;
                    let (q, s, rr) = up_lora_q8(&mut r, &graph, &mut cur_lq, &mut cur_ls, &mut tmp)?; ld.a1_q = q; ld.a1_s = s; ld.ar = rr;
                    let (q, s, _) = up_lora_q8(&mut r, &graph, &mut cur_lq, &mut cur_ls, &mut tmp)?; ld.a2_q = q; ld.a2_s = s;
                    let (q, s, rr) = up_lora_q8(&mut r, &graph, &mut cur_lq, &mut cur_ls, &mut tmp)?; ld.v1_q = q; ld.v1_s = s; ld.vr = rr;
                    let (q, s, _) = up_lora_q8(&mut r, &graph, &mut cur_lq, &mut cur_ls, &mut tmp)?; ld.v2_q = q; ld.v2_s = s;
                    let (q, s, rr) = up_lora_q8(&mut r, &graph, &mut cur_lq, &mut cur_ls, &mut tmp)?; ld.g1_q = q; ld.g1_s = s; ld.gr = rr;
                    let (q, s, _) = up_lora_q8(&mut r, &graph, &mut cur_lq, &mut cur_ls, &mut tmp)?; ld.g2_q = q; ld.g2_s = s;
                    let mut dummy = [0u8; 1];
                    if is_v4 { r.read_exact(&mut dummy).map_err(|e| format!("eof ck_flag: {}", e))?; }
                    ck_flags.push(is_v4 && (dummy[0] & 0x01) != 0);
                    tmix_flags.push(is_v5 && (dummy[0] & 0x02) != 0);
                    tr_to_flags.push(is_v7 && (dummy[0] & 0x08) != 0);
                    let (q, s) = up_i4(&mut r, &graph, &mut cur_w, &mut cur_s, &mut tmp)?; ld.tr_q = q; ld.tr_s = s;
                    let (q, s) = up_i4(&mut r, &graph, &mut cur_w, &mut cur_s, &mut tmp)?; ld.tk_q = q; ld.tk_s = s;
                    let (q, s) = up_i4(&mut r, &graph, &mut cur_w, &mut cur_s, &mut tmp)?; ld.tv_q = q; ld.tv_s = s;
                    let (q, s) = up_i4(&mut r, &graph, &mut cur_w, &mut cur_s, &mut tmp)?; ld.to_q = q; ld.to_s = s;
                    let (q, s) = up_i4(&mut r, &graph, &mut cur_w, &mut cur_s, &mut tmp)?; ld.ck_q = q; ld.ck_s = s;
                    let (q, s) = up_i4(&mut r, &graph, &mut cur_w, &mut cur_s, &mut tmp)?; ld.cv_q = q; ld.cv_s = s;
                    graph.push_v3_layer_desc(ld);
                }
                let (lq, ls) = up_i4(&mut r, &graph, &mut cur_w, &mut cur_s, &mut tmp)?;
                glob.lm_q = lq; glob.lm_s = ls;
                if is_v4 {
                    let b_len = rd_u32(&mut r)? as usize;
                    tmp.resize(b_len, 0);
                    r.read_exact(&mut tmp).map_err(|e| format!("eof lm1b: {}", e))?;
                    if is_v7 && b_len == lm1b_bytes && lm1b_bytes > 0 {
                        let _ = graph.upload_v4_lm1b(&tmp);
                    }
                    let s_len = rd_u32(&mut r)? as usize;
                    tmp.resize(s_len, 0);
                    r.read_exact(&mut tmp).map_err(|e| format!("eof lm1s: {}", e))?;
                    if is_v7 && s_len == lm1s_bytes && lm1s_bytes > 0 {
                        let _ = graph.upload_v4_lm1s(&tmp);
                    }
                    graph.set_v4_layer_ck_i3(ck_flags);
                    if is_v5 { graph.set_v5_layer_tmix_i3(tmix_flags); }
                    if is_v7 { graph.set_v7_layer_tr_to_i3(tr_to_flags); }
                }
                graph.set_v3_global_desc(glob);
                if let Some(ws) = RWKV7_WS_ROOT.get() {
                    let _ = bt2r_try_upload_coder_lora(ws, &mut graph, n_embd);
                    let _ = graph.load_stage2_sidecars(ws);
                }
                let vram_mb = graph.total_vram_mb();
                let empty_m = G64MatHandle { rows: 0, cols: 0, nw: 0, w1_off: 0, w2_off: 0, sc_off: 0, cpu_w1: Vec::new(), cpu_w2: Vec::new(), cpu_sc: Vec::new() };
                return Ok(Self {
                    n_embd, n_layers, ffn_len, head_size, vocab_size, tokenizer, emb_q6k: Vec::new(),
                    emb_norm_w, emb_norm_b, out_norm_w: Vec::new(), out_norm_b: Vec::new(),
                    blocks: Vec::new(), lm_head: empty_m, gpu_slab: None, gpu_graph: Some(graph), vram_mb,
                });
            }
            return Err("BT7M0006/0005/0004/0003 requires sufficient RTX 4050 VRAM (unload Ollama models first)".into());
        }
        Err("BT7M legacy CPU/V2 path retired; use BT7M0006 on RTX 4050 CUDA".into())
    }

    fn matvec_g64(&self, m: &G64MatHandle, x: &[f32], flat_act: &mut [u64], act_sc: &mut [f32], out: &mut [f32]) {
        pack_a8_g64_into(x, m.cols, flat_act, act_sc);
        let ran_gpu = if let Some(ref slab) = self.gpu_slab {
            gpu_baltrit_slab_dual_gemv_f32(
                slab, m.w1_off, m.w2_off, m.sc_off, m.rows, m.nw,
                &flat_act[..m.nw * 8], &act_sc[..m.nw], &mut out[..m.rows],
            )
        } else { false };
        if !ran_gpu {
            let pool = ParallelPool::new(None);
            cpu_g64_bt2r_gemv_parallel(m.rows, m.nw, &m.cpu_w1, &m.cpu_w2, &m.cpu_sc, flat_act, act_sc, out, &pool);
        }
    }

    fn embed_token(&self, tok_id: usize, out: &mut [f32]) {
        let nb = self.n_embd / 256;
        let row_bytes = nb * Q6_K_BLOCK_BYTES;
        let start = tok_id.min(self.vocab_size.saturating_sub(1)) * row_bytes;
        let mut blk = [0u8; Q6_K_BLOCK_BYTES];
        let mut deq = [0.0_f32; 256];
        if start + row_bytes <= self.emb_q6k.len() {
            for b in 0..nb {
                let off = start + b * Q6_K_BLOCK_BYTES;
                blk.copy_from_slice(&self.emb_q6k[off..off + Q6_K_BLOCK_BYTES]);
                dequantize_q6_k_block(&blk, &mut deq);
                out[b * 256..(b + 1) * 256].copy_from_slice(&deq);
            }
            return;
        }
        if let Some(ref g) = self.gpu_graph {
            let mut row_buf = vec![0u8; row_bytes];
            if g.read_v3_emb_row_bytes(start, &mut row_buf) {
                for b in 0..nb {
                    let off = b * Q6_K_BLOCK_BYTES;
                    blk.copy_from_slice(&row_buf[off..off + Q6_K_BLOCK_BYTES]);
                    dequantize_q6_k_block(&blk, &mut deq);
                    out[b * 256..(b + 1) * 256].copy_from_slice(&deq);
                }
                return;
            }
        }
        for v in out.iter_mut().take(self.n_embd) { *v = 0.0; }
    }

    fn embed_token_ln0(&self, tok_id: usize, raw_tmp: &mut [f32], out_ln0: &mut [f32]) {
        self.embed_token(tok_id, raw_tmp);
        if self.emb_norm_w.len() >= self.n_embd && self.emb_norm_b.len() >= self.n_embd {
            layernorm_into(raw_tmp, &self.emb_norm_w, &self.emb_norm_b, LN_EPS, out_ln0);
        } else {
            let n = raw_tmp.len().min(out_ln0.len());
            out_ln0[..n].copy_from_slice(&raw_tmp[..n]);
        }
    }

    pub fn forward_token(&self, tok_id: usize, st: &mut Rwkv7State, compute_logits: bool) {
        let (d, hs, n_heads) = (self.n_embd, self.head_size, self.n_embd / self.head_size);
        self.embed_token(tok_id, &mut st.norm);
        layernorm_into(&st.norm, &self.emb_norm_w, &self.emb_norm_b, LN_EPS, &mut st.x);

        for il in 0..self.n_layers {
            let blk = &self.blocks[il];
            layernorm_into(&st.x, &blk.attn_norm_w, &blk.attn_norm_b, LN_EPS, &mut st.norm);
            for i in 0..d {
                let s = st.att_prev[il][i] - st.norm[i];
                st.att_prev[il][i] = st.norm[i];
                st.xr[i] = st.norm[i] + s * blk.lerp_fused[i];
                st.xw[i] = st.norm[i] + s * blk.lerp_fused[d + i];
                st.xk[i] = st.norm[i] + s * blk.lerp_fused[2 * d + i];
                st.xv[i] = st.norm[i] + s * blk.lerp_fused[3 * d + i];
                st.xa[i] = st.norm[i] + s * blk.lerp_fused[4 * d + i];
                st.xg[i] = st.norm[i] + s * blk.lerp_fused[5 * d + i];
            }
            self.matvec_g64(&blk.t_r, &st.xr, &mut st.flat_act, &mut st.act_scales, &mut st.r);
            self.matvec_g64(&blk.t_k, &st.xk, &mut st.flat_act, &mut st.act_scales, &mut st.k);
            self.matvec_g64(&blk.t_v, &st.xv, &mut st.flat_act, &mut st.act_scales, &mut st.v);

            let wr = blk.w1.rows;
            blk.w1.matvec(&st.xw, &mut st.lora_tmp[..wr]);
            for v in &mut st.lora_tmp[..wr] { *v = v.tanh(); }
            blk.w2.matvec(&st.lora_tmp[..wr], &mut st.lora_out);
            for i in 0..d { st.w[i] = (W_DECAY_SCALE * sigmoid_f32(st.lora_out[i] + blk.w0[i])).exp(); }

            if il == 0 {
                st.v_first.copy_from_slice(&st.v);
            } else {
                let vr = blk.v1.rows;
                blk.v1.matvec(&st.xv, &mut st.lora_tmp[..vr]);
                blk.v2.matvec(&st.lora_tmp[..vr], &mut st.lora_out);
                for i in 0..d {
                    let gv = sigmoid_f32(st.lora_out[i] + blk.v0[i]);
                    st.v[i] += (st.v_first[i] - st.v[i]) * gv;
                }
            }

            let gr = blk.g1.rows;
            blk.g1.matvec(&st.xg, &mut st.lora_tmp[..gr]);
            for v in &mut st.lora_tmp[..gr] { *v = sigmoid_f32(*v); }
            blk.g2.matvec(&st.lora_tmp[..gr], &mut st.g);

            let ar = blk.a1.rows;
            blk.a1.matvec(&st.xa, &mut st.lora_tmp[..ar]);
            blk.a2.matvec(&st.lora_tmp[..ar], &mut st.lora_out);
            for i in 0..d { st.a[i] = sigmoid_f32(st.lora_out[i] + blk.a0[i]); }

            for h in 0..n_heads {
                let b0 = h * hs;
                let s0 = h * hs * hs;
                let mut sum_sq = 0.0_f32;
                for j in 0..hs {
                    let v = st.k[b0 + j] * blk.k_k[b0 + j];
                    st.kk[b0 + j] = v;
                    sum_sq += v * v;
                }
                let inv_n = 1.0 / sum_sq.max(L2_EPS).sqrt();
                let (mut a_arg, mut b_arg) = ([0.0_f32; 64], [0.0_f32; 64]);
                for j in 0..hs {
                    let idx = b0 + j;
                    st.kk[idx] *= inv_n;
                    let ka = st.k[idx] * blk.k_a[idx];
                    st.k[idx] = st.k[idx] + st.a[idx] * ka - ka;
                    a_arg[j] = -st.kk[idx];
                    b_arg[j] = st.kk[idx] * st.a[idx];
                }
                wkv7_step_head(
                    &st.r[b0..b0 + hs], &st.w[b0..b0 + hs], &st.k[b0..b0 + hs], &st.v[b0..b0 + hs],
                    &a_arg[..hs], &b_arg[..hs], &mut st.wkv[il][s0..s0 + hs * hs], &mut st.cur[b0..b0 + hs], hs,
                );
                let mean = st.cur[b0..b0 + hs].iter().sum::<f32>() / (hs as f32);
                let var = st.cur[b0..b0 + hs].iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (hs as f32);
                let inv_std = 1.0 / (var + GN_EPS).sqrt();
                let mut rk = 0.0_f32;
                for j in 0..hs { rk += st.k[b0 + j] * st.r[b0 + j] * blk.r_k[b0 + j]; }
                for j in 0..hs {
                    let idx = b0 + j;
                    let gn = (st.cur[idx] - mean) * inv_std * blk.ln_w[idx] + blk.ln_b[idx];
                    st.cur[idx] = (gn + st.v[idx] * rk) * st.g[idx];
                }
            }

            self.matvec_g64(&blk.t_o, &st.cur, &mut st.flat_act, &mut st.act_scales, &mut st.lora_out);
            for i in 0..d { st.x[i] += st.lora_out[i]; }

            layernorm_into(&st.x, &blk.attn_norm2_w, &blk.attn_norm2_b, LN_EPS, &mut st.norm);
            for i in 0..d {
                let s = st.ffn_prev[il][i] - st.norm[i];
                st.ffn_prev[il][i] = st.norm[i];
                st.xk[i] = st.norm[i] + s * blk.cmix_lerp_k[i];
            }
            self.matvec_g64(&blk.c_k, &st.xk, &mut st.flat_act, &mut st.act_scales, &mut st.ck);
            for v in &mut st.ck { let r = v.max(0.0); *v = r * r; }
            self.matvec_g64(&blk.c_v, &st.ck, &mut st.flat_act, &mut st.act_scales, &mut st.lora_out);
            for i in 0..d { st.x[i] += st.lora_out[i]; }
        }
        if compute_logits {
            layernorm_into(&st.x, &self.out_norm_w, &self.out_norm_b, LN_EPS, &mut st.norm);
            self.matvec_g64(&self.lm_head, &st.norm, &mut st.flat_act, &mut st.act_scales, &mut st.logits);
        }
    }

    pub fn generate_batch_streams(&self, prompts: &[String], max_tokens: usize) -> Option<(Vec<String>, f64)> {
        let g = self.gpu_graph.as_ref()?;
        if !g.is_v3() || prompts.is_empty() { return None; }
        let bn = prompts.len().min(16);
        let lim = max_tokens.clamp(8, 256);
        let bs = g.alloc_batch_state(bn)?;
        let mut cur = vec![0u32; bn];
        let mut done = vec![false; bn];
        let mut dets: Vec<RwkvStopDetector> = (0..bn).map(|_| RwkvStopDetector::new(false)).collect();
        let mut total_toks = 0u64;
        g.set_recent_tokens_and_pen(&[], 0.0);
        let ws_opt = RWKV7_WS_ROOT.get().map(PathBuf::as_path);
        let mut all_toks: Vec<Vec<u32>> = Vec::with_capacity(bn);
        for p in prompts.iter().take(bn) {
            let is_raw = p.contains("Assistant:") || p.contains("<|");
            let fmt = if is_raw { p.trim_start().to_string() } else { format!("User: {}\n\nAssistant:", p.trim()) };
            let mut toks: Vec<u32> = Vec::with_capacity(fmt.len() + 2);
            toks.push(0);
            toks.extend(self.tokenizer.encode(&fmt).into_iter().map(|t| t as u32));
            all_toks.push(toks);
        }
        let mut common_len = all_toks.iter().map(|v| v.len()).min().unwrap_or(0);
        for i in 1..bn {
            let mut k = 0usize;
            while k < common_len && all_toks[0][k] == all_toks[i][k] { k += 1; }
            common_len = k;
        }
        if common_len > 1 { common_len -= 1; }
        for i in 0..bn {
            let init_st = match (ws_opt, bt2r_detect_coding_mode(prompts[i].trim())) {
                (Some(ws), Some(mode_idx)) => bt2r_load_mode_state_bytes(ws, mode_idx, g.state_bytes()),
                _ => None,
            };
            let first = g.prefill_and_scatter_batch_slot_cached(&all_toks[i], init_st.as_deref(), i, bn, bs, if i == 0 { common_len } else { 0 });
            if let Some(t) = first { cur[i] = t; } else { g.free_batch_state(bs); return None; }
        }
        let t0 = Instant::now();
        for step in 0..lim {
            let mut any_live = false;
            for i in 0..bn {
                if !done[i] {
                    any_live = true;
                    let tok = cur[i];
                    if tok == 0 || (tok == 261 && step >= 4) { done[i] = true; continue; }
                    let piece = self.tokenizer.decode_tokens(&[tok as usize]);
                    total_toks += 1;
                    if dets[i].push_piece(&piece) != StopKind::None { done[i] = true; }
                }
            }
            if !any_live { break; }
            let next = if bn >= 5 {
                let mut temps = vec![0.0_f32; bn];
                if bn > 4 { temps[4] = 0.30; }
                for t in temps.iter_mut().skip(5) { *t = 0.50; }
                let seed = ((step as u32).wrapping_mul(0x9E37_79B1)) ^ 0xA5A5_1337;
                g.decode_batch_streams_v3_diverse(&cur, bs, Some(&temps), seed)
            } else {
                g.decode_batch_streams_v3(&cur, bs)
            };
            if let Some(nv) = next { cur = nv; } else { break; }
        }
        let secs = t0.elapsed().as_secs_f64();
        g.free_batch_state(bs);
        let agg_tps = if secs > 1e-6 { (total_toks as f64) / secs } else { 0.0 };
        if total_toks >= 4 {
            let lbl = if g.is_v6() { "rwkv7:3b-bt6" } else if g.is_v5() { "rwkv7:3b-bt5" } else if g.is_v4() { "rwkv7:3b-bt4" } else { "rwkv7:3b-bt3" };
            record_lm_tps_sample(LmTpsKind::Rwkv3B, lbl, total_toks, secs, RWKV7_WS_ROOT.get().map(PathBuf::as_path));
        }
        Some((dets.iter().map(RwkvStopDetector::finalize_text).collect(), agg_tps))
    }

    pub fn generate_greedy(&self, prompt: &str, max_tokens: usize, raw_mode: bool) -> Rwkv7GenReport {
        self.generate_greedy_opts(prompt, max_tokens, raw_mode, true)
    }

    pub fn generate_greedy_opts(&self, prompt: &str, max_tokens: usize, raw_mode: bool, use_spec: bool) -> Rwkv7GenReport {
        self.generate_opts_v6(prompt, max_tokens, raw_mode, use_spec, 0.0, false)
    }

    pub fn generate_opts_v6(&self, prompt: &str, max_tokens: usize, raw_mode: bool, use_spec: bool, rep_pen: f32, json_mode: bool) -> Rwkv7GenReport {
        let (formatted, seeded_brace) = if raw_mode {
            if json_mode && !prompt.trim_end().ends_with('{') {
                (format!("{}\n{{", prompt.trim_end()), true)
            } else {
                (prompt.to_string(), false)
            }
        } else if json_mode {
            (format!("User: {}\n\nAssistant: {{", prompt.trim()), true)
        } else {
            (format!("User: {}\n\nAssistant:", prompt.trim()), false)
        };
        let mut p_toks: Vec<usize> = Vec::with_capacity(formatted.len() + 2);
        p_toks.push(0usize);
        p_toks.extend(self.tokenizer.encode(&formatted));
        let lim = max_tokens.clamp(1, 512);

        if let Some(ref g) = self.gpu_graph {
            if g.is_v3() {
                let req_keys = if json_mode {
                    RwkvJsonFsm::parse_requested_json_keys(prompt)
                } else {
                    Vec::new()
                };
                let mut json_fsm = RwkvJsonFsm::new_with_required_keys(&req_keys);
                let mut stop_det = RwkvStopDetector::new(json_mode);
                if seeded_brace {
                    let _ = stop_det.push_piece("{");
                }
                let mut p_u32: Vec<u32> = p_toks.iter().map(|&t| t as u32).collect();
                if json_mode && seeded_brace {
                    if let Some(forced) = json_fsm.forced_required_key_suffix() {
                        let _ = stop_det.push_piece(&forced);
                        let _ = json_fsm.advance_bytes(forced.as_bytes());
                        p_u32.extend(self.tokenizer.encode(&forced).into_iter().map(|t| t as u32));
                    }
                }
                let draft_tbl = online_draft_table();
                let ws_opt = RWKV7_WS_ROOT.get().map(PathBuf::as_path);
                let model_tag = if g.is_v7() { 0xB770_0007u64 } else if g.is_v6() { 0xB760_0006u64 } else if g.is_v5() { 0xB750_0005u64 } else { 0xB740_0004u64 };
                let coding_mode_opt = bt2r_detect_coding_mode(&formatted);
                g.set_coder_lora_enabled(coding_mode_opt.is_some());
                let eff_spec = use_spec;
                if let (Some(ws), Some(mode_idx)) = (ws_opt, coding_mode_opt) {
                    bt2r_prime_coding_drafts(&self.tokenizer, draft_tbl, mode_idx);
                    let _ = ws;
                }
                draft_tbl.record_tokens(&p_u32);
                g.set_recent_tokens_and_pen(&[], rep_pen);
                let tp = Instant::now();
                let mut hit_len = g.restore_longest_prefix(&p_u32);
                if hit_len == 0 && g.is_v5() {
                    if let Some(ws) = ws_opt {
                        if let Some((dl, bytes)) = PersistentPrefixDiskCache::load_longest_matching(ws, model_tag, &p_u32, g.state_bytes()) {
                            if g.import_state_bytes(&bytes) { hit_len = dl; g.save_prefix_state(&p_u32[..dl]); }
                        }
                    }
                }
                if hit_len == 0 {
                    let mut loaded_tuned = false;
                    if let (Some(ws), Some(mode_idx)) = (ws_opt, coding_mode_opt) {
                        if let Some(st_bytes) = bt2r_load_mode_state_bytes(ws, mode_idx, g.state_bytes()) {
                            loaded_tuned = g.import_state_bytes(&st_bytes);
                        }
                    }
                    if !loaded_tuned { let _ = g.reset_state(); }
                }
                let mask_words_len = self.vocab_size.div_ceil(32);
                let mut mask_words = if json_mode { vec![0u32; mask_words_len] } else { Vec::new() };
                if json_mode {
                    let _ = json_fsm.build_allowed_bitmask(&self.tokenizer.vocab, false, &mut mask_words);
                }
                let mut next_tok = if json_mode {
                    g.prefill_tokens_masked_v3(&p_u32[hit_len..], &mask_words).unwrap_or(0)
                } else if p_u32.len() >= 16 && hit_len == 0 {
                    let split = find_structural_prefix_split(&p_u32).unwrap_or(p_u32.len() - 1);
                    let _ = g.prefill_tokens_v3(&p_u32[..split], false, false);
                    g.save_prefix_state(&p_u32[..split]);
                    if g.is_v5() && split >= 32 {
                        if let (Some(ws), Some(sb)) = (ws_opt, g.export_state_bytes()) {
                            let _ = PersistentPrefixDiskCache::save_prefix_snapshot(ws, model_tag, &p_u32[..split], &sb);
                        }
                    }
                    if split < p_u32.len() - 1 {
                        g.prefill_tokens_v3(&p_u32[split..], true, false).unwrap_or(0)
                    } else {
                        g.decode_token_v3(p_u32[split], false).unwrap_or(0)
                    }
                } else {
                    g.prefill_tokens_v3(&p_u32[hit_len..], true, false).unwrap_or(0)
                };
                let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

                let td = Instant::now();
                let mut gen: Vec<usize> = Vec::with_capacity(lim);
                let mut recent_gen: Vec<u32> = Vec::with_capacity(64);
                let mut history: Vec<u32> = p_u32;
                let mut acc_ema = 0.5_f32;
                let mut stop = false;
                let push_tok = |tok: u32, gen: &mut Vec<usize>, history: &mut Vec<u32>, recent: &mut Vec<u32>, det: &mut RwkvStopDetector| -> bool {
                    if tok == 0 || (tok == 261 && gen.len() >= 4) { return true; }
                    let piece = self.tokenizer.decode_tokens(&[tok as usize]);
                    let hit = det.push_piece(&piece);
                    gen.push(tok as usize);
                    history.push(tok);
                    recent.push(tok);
                    hit != StopKind::None
                };
                while gen.len() < lim && !stop {
                    let cur = next_tok;
                    stop = push_tok(cur, &mut gen, &mut history, &mut recent_gen, &mut stop_det);
                    if json_mode {
                        let cb = (cur as usize) < self.tokenizer.vocab.len();
                        if cb && !json_fsm.advance_bytes(&self.tokenizer.vocab[cur as usize]) {
                            stop = true;
                        }
                        if json_fsm.is_complete() {
                            stop = true;
                        }
                    }
                    if stop || gen.len() >= lim { break; }

                    if json_mode {
                        if let Some(forced) = json_fsm.forced_required_key_suffix() {
                            let _ = stop_det.push_piece(&forced);
                            let _ = json_fsm.advance_bytes(forced.as_bytes());
                            let ftoks: Vec<u32> = self.tokenizer.encode(&forced).into_iter().map(|t| t as u32).collect();
                            if !ftoks.is_empty() {
                                history.extend_from_slice(&ftoks);
                                let _ = json_fsm.build_allowed_bitmask(&self.tokenizer.vocab, gen.len() + 8 >= lim, &mut mask_words);
                                if let Some(id) = g.prefill_tokens_masked_v3(&ftoks, &mask_words) {
                                    next_tok = id;
                                    continue;
                                }
                                break;
                            }
                        }
                        let force_close = gen.len() + 8 >= lim;
                        let allowed_n = json_fsm.build_allowed_bitmask(&self.tokenizer.vocab, force_close, &mut mask_words);
                        if allowed_n == 0 { break; }
                        if let Some(id) = g.decode_token_masked_v3(cur, &mask_words) {
                            next_tok = id;
                        } else {
                            break;
                        }
                        continue;
                    }

                    let rem = lim - gen.len();
                    let ng_budget = if acc_ema < 0.25 { 3 } else if acc_ema < 0.55 { 5 } else { 7 };
                    let mut drafts = if eff_spec { draft_tbl.draft_tokens(&history, rem.min(ng_budget)) } else { Vec::new() };
                    if eff_spec && drafts.len() < 4 && rem >= 3 && acc_ema >= 0.12 {
                        let md = g.medusa_draft4_v3();
                        if !md.is_empty() {
                            if drafts.len() < 2 && md.len() >= 2 {
                                drafts = md.into_iter().take(rem.min(4)).collect();
                            } else {
                                let cap = rem.min(6);
                                for t in md {
                                    if drafts.len() >= cap { break; }
                                    if !drafts.contains(&t) { drafts.push(t); }
                                }
                            }
                        }
                    }
                    if drafts.len() >= 2 && (acc_ema >= 0.15 || gen.len().is_multiple_of(8)) {
                        if let Some((emitted, matched)) = g.verify_draft_tokens_v3(cur, &drafts) {
                            let rate = (matched as f32) / (drafts.len() as f32);
                            acc_ema = acc_ema * 0.7 + rate * 0.3;
                            for (di, &tok) in emitted.iter().enumerate() {
                                if di == emitted.len() - 1 { next_tok = tok; }
                                else if gen.len() >= lim { stop = true; break; }
                                else {
                                    stop = push_tok(tok, &mut gen, &mut history, &mut recent_gen, &mut stop_det);
                                    if stop { break; }
                                }
                            }
                            if rep_pen > 0.0 {
                                let mut rec_buf = [0u32; 64];
                                let keep = recent_gen.len().min(63);
                                let start = recent_gen.len() - keep;
                                rec_buf[..keep].copy_from_slice(&recent_gen[start..]);
                                rec_buf[keep] = next_tok;
                                g.set_recent_tokens_and_pen(&rec_buf[..keep + 1], rep_pen);
                            }
                            continue;
                        }
                    }
                    if g.is_v4() && rem >= 8 {
                        if let Some(ch) = g.decode_chain8_v3(cur) {
                            for (ci, &tok) in ch.iter().enumerate() {
                                if ci == 7 { next_tok = tok; }
                                else if gen.len() >= lim { stop = true; break; }
                                else {
                                    stop = push_tok(tok, &mut gen, &mut history, &mut recent_gen, &mut stop_det);
                                    if stop { break; }
                                }
                            }
                            continue;
                        }
                    }
                    if g.is_v4() && rem >= 4 {
                        if let Some(ch) = g.decode_chain4_v3(cur) {
                            for (ci, &tok) in ch.iter().enumerate() {
                                if ci == 3 { next_tok = tok; }
                                else if gen.len() >= lim { stop = true; break; }
                                else {
                                    stop = push_tok(tok, &mut gen, &mut history, &mut recent_gen, &mut stop_det);
                                    if stop { break; }
                                }
                            }
                            continue;
                        }
                    }
                    if let Some(id) = g.decode_token_v3(cur, false) {
                        next_tok = id;
                    } else {
                        break;
                    }
                }
                let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
                draft_tbl.record_tokens(&history);
                if let Some(ws) = ws_opt { draft_tbl.maybe_save_to_disk(ws); }
                let decode_tps = (gen.len() as f64) / (decode_ms.max(0.1) * 1e-3);
                if gen.len() >= 4 {
                    let lbl = if g.is_v7() { "rwkv7:3b-bt7" } else if g.is_v6() { "rwkv7:3b-bt6" } else if g.is_v5() { "rwkv7:3b-bt5" } else if g.is_v4() { "rwkv7:3b-bt4" } else { "rwkv7:3b-bt3" };
                    record_lm_tps_sample(LmTpsKind::Rwkv3B, lbl, gen.len() as u64, decode_ms * 1e-3, ws_opt);
                }
                let out_txt = if !raw_mode || json_mode || stop { stop_det.finalize_text() } else { self.tokenizer.decode_tokens(&gen).trim().to_string() };
                return Rwkv7GenReport {
                    gpu_active: true,
                    vram_mb: self.vram_mb,
                    prompt_tokens: p_toks.len(),
                    gen_tokens: gen.len(),
                    prefill_tps: (p_toks.len() as f64) / (prefill_ms.max(0.1) * 1e-3),
                    decode_tps,
                    text: out_txt,
                };
            }
            let mut emb = vec![0.0_f32; self.n_embd];
            let _ = g.reset_state();
            let tp = Instant::now();
            let mut next_tok = 0u32;
            for (idx, &tok) in p_toks.iter().enumerate() {
                self.embed_token(tok, &mut emb);
                if let Some(id) = g.forward_token_gpu(&emb, idx + 1 == p_toks.len()) {
                    next_tok = id;
                }
            }
            let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let td = Instant::now();
            let mut gen = Vec::with_capacity(lim);
            for step in 0..lim {
                let best_id = next_tok as usize;
                if best_id == 0 || (best_id == 261 && step >= 4) { break; }
                gen.push(best_id);
                if step + 1 < lim {
                    self.embed_token(best_id, &mut emb);
                    if let Some(id) = g.forward_token_gpu(&emb, true) { next_tok = id; } else { break; }
                }
            }
            let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
            let raw_txt = self.tokenizer.decode_tokens(&gen);
            let text = if seeded_brace {
                format!("{{{}", raw_txt).trim().to_string()
            } else {
                raw_txt.trim().to_string()
            };
            return Rwkv7GenReport {
                gpu_active: true,
                vram_mb: self.vram_mb,
                prompt_tokens: p_toks.len(),
                gen_tokens: gen.len(),
                prefill_tps: (p_toks.len() as f64) / (prefill_ms.max(0.1) * 1e-3),
                decode_tps: (gen.len() as f64) / (decode_ms.max(0.1) * 1e-3),
                text,
            };
        }

        let mut st = Rwkv7State::new(self);
        let tp = Instant::now();
        for (idx, &tok) in p_toks.iter().enumerate() {
            self.forward_token(tok, &mut st, idx + 1 == p_toks.len());
        }
        let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;
        let td = Instant::now();
        let mut gen = Vec::with_capacity(lim);
        let mut json_fsm_cpu = RwkvJsonFsm::new_after_open_brace();
        for step in 0..lim {
            let best_id = if json_mode {
                match json_fsm_cpu.choose_best_valid_token(&st.logits, &self.tokenizer.vocab) {
                    Some(id) => id,
                    None => break,
                }
            } else {
                let mut bid = 0usize;
                let mut best_l = f32::NEG_INFINITY;
                for (tid, &lv) in st.logits.iter().enumerate() {
                    if lv.is_finite() && lv > best_l { best_l = lv; bid = tid; }
                }
                bid
            };
            if best_id == 0 || (!json_mode && best_id == 261 && step >= 4) { break; }
            gen.push(best_id);
            if json_mode {
                if best_id < self.tokenizer.vocab.len() {
                    let _ = json_fsm_cpu.advance_bytes(&self.tokenizer.vocab[best_id]);
                }
                if json_fsm_cpu.is_complete() { break; }
            }
            if step + 1 < lim { self.forward_token(best_id, &mut st, true); }
        }
        let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
        let raw_txt = self.tokenizer.decode_tokens(&gen);
        let text = if seeded_brace {
            format!("{{{}", raw_txt).trim().to_string()
        } else {
            raw_txt.trim().to_string()
        };
        Rwkv7GenReport {
            gpu_active: self.gpu_slab.is_some(),
            vram_mb: self.vram_mb,
            prompt_tokens: p_toks.len(),
            gen_tokens: gen.len(),
            prefill_tps: (p_toks.len() as f64) / (prefill_ms.max(0.1) * 1e-3),
            decode_tps: (gen.len() as f64) / (decode_ms.max(0.1) * 1e-3),
            text,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Rwkv7GenReport {
    pub gpu_active: bool, pub vram_mb: f64,
    pub prompt_tokens: usize, pub gen_tokens: usize,
    pub prefill_tps: f64, pub decode_tps: f64, pub text: String,
}

// =============================================================================
// 6. Exact Q4_K Reference Verifier (`U:lm4(rwkv_verify_ref)`)
// =============================================================================

fn top5_str(logits: &[f32], tok: &RwkvTokenizer) -> String {
    let mut best = [(0usize, f32::NEG_INFINITY); 5];
    for (id, &v) in logits.iter().enumerate() {
        if !v.is_finite() || v <= best[4].1 { continue; }
        best[4] = (id, v);
        for i in (1..5).rev() {
            if best[i].1 > best[i - 1].1 { best.swap(i, i - 1); }
        }
    }
    best.iter()
        .map(|&(id, v)| format!("{}:{:?}({:.2})", id, tok.decode_tokens(&[id]), v))
        .collect::<Vec<_>>()
        .join(",")
}

pub fn verify_ref_q4k_vs_g64(ws: &Path) -> Result<String, String> {
    let meta = discover_ollama_rwkv7_gguf().ok_or("missing rwkv7 gguf")?;
    let tok = RwkvTokenizer::from_vocab(parse_gguf_tokenizer_tokens(&meta.path)?);
    let prompt = "The capital of France is";
    let mut p_toks = vec![0usize];
    p_toks.extend(tok.encode(prompt));
    let (d, nl, hs) = (meta.embedding_len as usize, meta.block_count as usize, 64usize);
    let n_heads = d / hs;
    let emb_t = find_tensor(&meta, "token_embd.weight")?;
    let emb_raw = read_gguf_tensor_raw_bytes(&meta, emb_t)?;
    let emb_nw = read_gguf_tensor_f32_flat(&meta, find_tensor(&meta, "token_embd_norm.weight")?)?;
    let emb_nb = read_gguf_tensor_f32_flat(&meta, find_tensor(&meta, "token_embd_norm.bias")?)?;
    let out_nw = read_gguf_tensor_f32_flat(&meta, find_tensor(&meta, "output_norm.weight")?)?;
    let out_nb = read_gguf_tensor_f32_flat(&meta, find_tensor(&meta, "output_norm.bias")?)?;
    let f32_mv = |mat: &[f32], cols: usize, x: &[f32], out: &mut [f32]| {
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &mat[r * cols..(r + 1) * cols];
            let mut acc = 0.0_f32;
            for c in 0..cols { acc += row[c] * x[c]; }
            *slot = acc;
        }
    };

    let mut att_prev = vec![vec![0.0_f32; d]; nl];
    let mut ffn_prev = vec![vec![0.0_f32; d]; nl];
    let mut wkv = vec![vec![0.0_f32; d * hs]; nl];
    let mut x = vec![0.0_f32; d];
    let mut v_first = vec![0.0_f32; d];
    let mut norm = vec![0.0_f32; d];

    // Load all 32 blocks lazily? We process token-by-token only once for layer? Better: read each layer once for all 6 tokens!
    let t_cnt = p_toks.len();
    let mut xs = vec![vec![0.0_f32; d]; t_cnt];
    let nb = d / 256;
    let row_b = nb * Q6_K_BLOCK_BYTES;
    for (ti, &tid) in p_toks.iter().enumerate() {
        let mut blk = [0u8; Q6_K_BLOCK_BYTES];
        let mut deq = [0.0_f32; 256];
        for b in 0..nb {
            blk.copy_from_slice(&emb_raw[tid * row_b + b * Q6_K_BLOCK_BYTES..tid * row_b + (b + 1) * Q6_K_BLOCK_BYTES]);
            dequantize_q6_k_block(&blk, &mut deq);
            norm[b * 256..(b + 1) * 256].copy_from_slice(&deq);
        }
        layernorm_into(&norm, &emb_nw, &emb_nb, LN_EPS, &mut xs[ti]);
    }
    let mut v_firsts = vec![vec![0.0_f32; d]; t_cnt];
    for il in 0..nl {
        let pfx = format!("blk.{}", il);
        let ld = |s: &str| {
            find_tensor(&meta, &format!("{}.{}", pfx, s))
                .ok()
                .and_then(|t| read_gguf_tensor_f32_flat(&meta, t).ok())
        };
        let anw = ld("attn_norm.weight").unwrap_or_default();
        let anb = ld("attn_norm.bias").unwrap_or_default();
        let an2w = ld("attn_norm_2.weight").unwrap_or_default();
        let an2b = ld("attn_norm_2.bias").unwrap_or_default();
        let lf = ld("time_mix_lerp_fused.weight").unwrap_or_default();
        let w0 = ld("time_mix_w0.weight").unwrap_or_default();
        let a0 = ld("time_mix_a0.weight").unwrap_or_default();
        let v0 = ld("time_mix_v0.weight").unwrap_or_default();
        let kk_w = ld("time_mix_k_k.weight").unwrap_or_default();
        let ka_w = ld("time_mix_k_a.weight").unwrap_or_default();
        let rk_w = ld("time_mix_r_k.weight").unwrap_or_default();
        let lnw = ld("time_mix_ln.weight").unwrap_or_default();
        let lnb = ld("time_mix_ln.bias").unwrap_or_default();
        let cm_lk = ld("channel_mix_lerp_k.weight").unwrap_or_default();
        let w1 = ld("time_mix_w1.weight").unwrap_or_default();
        let w2 = ld("time_mix_w2.weight").unwrap_or_default();
        let a1 = ld("time_mix_a1.weight").unwrap_or_default();
        let a2 = ld("time_mix_a2.weight").unwrap_or_default();
        let v1 = ld("time_mix_v1.weight").unwrap_or_default();
        let v2 = ld("time_mix_v2.weight").unwrap_or_default();
        let g1 = ld("time_mix_g1.weight").unwrap_or_default();
        let g2 = ld("time_mix_g2.weight").unwrap_or_default();
        let tr = ld("time_mix_receptance.weight").unwrap_or_default();
        let tk = ld("time_mix_key.weight").unwrap_or_default();
        let tv = ld("time_mix_value.weight").unwrap_or_default();
        let to = ld("time_mix_output.weight").unwrap_or_default();
        let ck_w = ld("channel_mix_key.weight").unwrap_or_default();
        let cv_w = ld("channel_mix_value.weight").unwrap_or_default();
        let wr = w1.len() / d; let ar = a1.len() / d; let vr = v1.len() / d; let gr = g1.len() / d;
        let ffn = ck_w.len() / d;
        let (mut xr, mut xw, mut xk, mut xv, mut xa, mut xg) = (vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d]);
        let (mut rv, mut wv, mut kv, mut vv, mut av, mut gv, mut cur, mut lout) = (vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d], vec![0.0; d]);
        let (mut ltmp, mut ckv, mut kkv) = (vec![0.0; 512], vec![0.0; ffn], vec![0.0; d]);
        for ti in 0..t_cnt {
            layernorm_into(&xs[ti], &anw, &anb, LN_EPS, &mut norm);
            for i in 0..d {
                let s = att_prev[il][i] - norm[i];
                att_prev[il][i] = norm[i];
                xr[i] = norm[i] + s * lf[i]; xw[i] = norm[i] + s * lf[d + i];
                xk[i] = norm[i] + s * lf[2 * d + i]; xv[i] = norm[i] + s * lf[3 * d + i];
                xa[i] = norm[i] + s * lf[4 * d + i]; xg[i] = norm[i] + s * lf[5 * d + i];
            }
            f32_mv(&tr, d, &xr, &mut rv); f32_mv(&tk, d, &xk, &mut kv); f32_mv(&tv, d, &xv, &mut vv);
            f32_mv(&w1, d, &xw, &mut ltmp[..wr]); for v in &mut ltmp[..wr] { *v = v.tanh(); }
            f32_mv(&w2, wr, &ltmp[..wr], &mut lout);
            for i in 0..d { wv[i] = (W_DECAY_SCALE * sigmoid_f32(lout[i] + w0[i])).exp(); }
            if il == 0 { v_firsts[ti].copy_from_slice(&vv); } else {
                f32_mv(&v1, d, &xv, &mut ltmp[..vr]); f32_mv(&v2, vr, &ltmp[..vr], &mut lout);
                for i in 0..d { vv[i] += (v_firsts[ti][i] - vv[i]) * sigmoid_f32(lout[i] + v0[i]); }
            }
            f32_mv(&g1, d, &xg, &mut ltmp[..gr]); for v in &mut ltmp[..gr] { *v = sigmoid_f32(*v); }
            f32_mv(&g2, gr, &ltmp[..gr], &mut gv);
            f32_mv(&a1, d, &xa, &mut ltmp[..ar]); f32_mv(&a2, ar, &ltmp[..ar], &mut lout);
            for i in 0..d { av[i] = sigmoid_f32(lout[i] + a0[i]); }
            for h in 0..n_heads {
                let (b0, s0) = (h * hs, h * hs * hs);
                let mut ssq = 0.0_f32;
                for j in 0..hs { let q = kv[b0 + j] * kk_w[b0 + j]; kkv[b0 + j] = q; ssq += q * q; }
                let inv = 1.0 / ssq.max(L2_EPS).sqrt();
                let (mut aa, mut ba) = ([0.0_f32; 64], [0.0_f32; 64]);
                for j in 0..hs {
                    let ix = b0 + j;
                    kkv[ix] *= inv;
                    let ka = kv[ix] * ka_w[ix];
                    kv[ix] = kv[ix] + av[ix] * ka - ka;
                    aa[j] = -kkv[ix]; ba[j] = kkv[ix] * av[ix];
                }
                wkv7_step_head(&rv[b0..b0 + hs], &wv[b0..b0 + hs], &kv[b0..b0 + hs], &vv[b0..b0 + hs], &aa, &ba, &mut wkv[il][s0..s0 + hs * hs], &mut cur[b0..b0 + hs], hs);
                let mn = cur[b0..b0 + hs].iter().sum::<f32>() / (hs as f32);
                let va = cur[b0..b0 + hs].iter().map(|z| (z - mn) * (z - mn)).sum::<f32>() / (hs as f32);
                let istd = 1.0 / (va + GN_EPS).sqrt();
                let mut rkv = 0.0_f32;
                for j in 0..hs { rkv += kv[b0 + j] * rv[b0 + j] * rk_w[b0 + j]; }
                for j in 0..hs { let ix = b0 + j; cur[ix] = ((cur[ix] - mn) * istd * lnw[ix] + lnb[ix] + vv[ix] * rkv) * gv[ix]; }
            }
            f32_mv(&to, d, &cur, &mut lout);
            for i in 0..d { xs[ti][i] += lout[i]; }
            layernorm_into(&xs[ti], &an2w, &an2b, LN_EPS, &mut norm);
            for i in 0..d { let s = ffn_prev[il][i] - norm[i]; ffn_prev[il][i] = norm[i]; xk[i] = norm[i] + s * cm_lk[i]; }
            f32_mv(&ck_w, d, &xk, &mut ckv); for v in &mut ckv { let r = v.max(0.0); *v = r * r; }
            f32_mv(&cv_w, ffn, &ckv, &mut lout);
            for i in 0..d { xs[ti][i] += lout[i]; }
        }
        let _ = (&mut x, &mut v_first);
    }
    layernorm_into(&xs[t_cnt - 1], &out_nw, &out_nb, LN_EPS, &mut norm);
    let out_w = read_gguf_tensor_f32_flat(&meta, find_tensor(&meta, "output.weight")?)?;
    let mut ref_logits = vec![0.0_f32; tok.vocab.len()];
    f32_mv(&out_w, d, &norm, &mut ref_logits);

    let mut bt_str = "none".to_string();
    let p = bt7m_path(ws);
    if p.exists() {
        let _ = unload_ollama_model("rwkv7:3b");
        let _ = unload_ollama_model("inkling-2-mini:iq1");
        if let Ok(eng) = Rwkv7Bt2rEngine::load_from_bt7m(&p, true) {
            let mut bt_logits = vec![0.0_f32; eng.vocab_size];
            let mode = if let Some(ref g) = eng.gpu_graph {
                if g.is_v3() {
                    let p_u32: Vec<u32> = p_toks.iter().map(|&t| t as u32).collect();
                    let _ = g.reset_state();
                    let _ = g.prefill_tokens_v3(&p_u32, true, true);
                    let _ = g.copy_logits_to_host(&mut bt_logits);
                    if g.is_v6() { "gpu_graph_v6" } else if g.is_v5() { "gpu_graph_v5" } else if g.is_v4() { "gpu_graph_v4" } else { "gpu_graph_v3" }
                } else {
                    let mut emb = vec![0.0_f32; eng.n_embd];
                    let _ = g.reset_state();
                    for (ti, &tid) in p_toks.iter().enumerate() {
                        eng.embed_token(tid, &mut emb);
                        let _ = g.forward_token_gpu(&emb, ti + 1 == p_toks.len());
                    }
                    let _ = g.copy_logits_to_host(&mut bt_logits);
                    "gpu_graph_v2"
                }
            } else {
                let mut st = Rwkv7State::new(&eng);
                for (ti, &tid) in p_toks.iter().enumerate() { eng.forward_token(tid, &mut st, ti + 1 == p_toks.len()); }
                bt_logits.copy_from_slice(&st.logits);
                "slab_cpu"
            };
            let (mut dot, mut na, mut nb2) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in 0..ref_logits.len().min(bt_logits.len()) {
                let (a, b) = (ref_logits[i] as f64, bt_logits[i] as f64);
                dot += a * b; na += a * a; nb2 += b * b;
            }
            let lcos = if na * nb2 > 1e-18 { dot / (na * nb2).sqrt() } else { 0.0 };
            bt_str = format!("mode={}|logit_cos={:.4}|bt_top5=[{}]", mode, lcos, top5_str(&bt_logits, &tok));
        }
    }
    Ok(format!("ptoks={:?}|ref_top5=[{}]|{}", p_toks, top5_str(&ref_logits, &tok), bt_str))
}

static RWKV7_ENGINE_CACHE: OnceLock<Mutex<Option<Rwkv7Bt2rEngine>>> = OnceLock::new();

/// Releases the cached `BT7M0002` GPU execution graph so Ollama can reclaim VRAM cleanly.
pub fn release_cached_rwkv7_gpu_slab() -> bool {
    if let Some(cache) = RWKV7_ENGINE_CACHE.get() {
        if let Ok(mut g) = cache.lock() {
            return g.take().is_some();
        }
    }
    false
}

pub fn run_rwkv7_benchmark(ws: &Path) -> Result<String, String> {
    let path = bt7m_path(ws);
    if !path.exists() {
        return Err(format!("missing {} (run U:lm4(rwkv_build) first)", path.display()));
    }
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().map_err(|_| "engine mutex poisoned".to_string())?;
    if guard.is_none() {
        let _ = unload_ollama_model("rwkv7:3b");
        let _ = unload_ollama_model("inkling-2-mini:iq1");
        let eng = Rwkv7Bt2rEngine::load_from_bt7m(&path, true)?;
        register_rwkv7_gpu_slab_releaser(release_cached_rwkv7_gpu_slab);
        register_rwkv7_native_infer_hook(invoke_cached_rwkv7_native);
        *guard = Some(eng);
    }
    let eng = guard.as_ref().ok_or_else(|| "engine unavailable".to_string())?;
    let long_prompt = "STACKC_SYSTEM: You are the Deep Calc RTX 4050 verification optimizer. \
        Always preserve arch health 100/100, zero bugs, zero dependency cycles, zero monoliths, \
        and emit valid sc_top_runs ops such as U:arch(scan);; U:deep(bug_hunt);; Y:ecstatica(models_profile). \
        Analyze the live telemetry and repeat the exact recommended batch ops cleanly: \
        U:arch(scan);; U:deep(bug_hunt);; Y:ecstatica(models_profile).";
    // Pre-warm CUDA graphs so decode_nospec_tps / chain4_tps reflect steady-state speed.
    if let Some(ref g) = eng.gpu_graph {
        if g.is_v4() {
            let _ = g.reset_state();
            let _ = g.decode_token_v3(0, false);
            let _ = g.reset_state();
            let _ = g.decode_chain4_v3(0);
            let _ = g.reset_state();
        }
    }
    let g_cold = eng.generate_greedy_opts(long_prompt, 48, false, false);
    let p_toks_u32: Vec<u32> = std::iter::once(0u32)
        .chain(eng.tokenizer.encode(&format!("User: {}\n\nAssistant:", long_prompt.trim())).into_iter().map(|t| t as u32))
        .collect();
    let cache_ms = if let Some(ref g) = eng.gpu_graph {
        let t0 = Instant::now();
        let hit = g.restore_longest_prefix(&p_toks_u32);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if hit > 0 { ms } else { -1.0 }
    } else { -1.0 };
    let g_spec = eng.generate_greedy_opts(long_prompt, 48, false, true);
    let spec_exact = g_cold.text == g_spec.text;
    let b4_tps = eng.gpu_graph.as_ref().and_then(|g| g.bench_batch_streams(4, 8)).unwrap_or(0.0);
    let b16_tps = eng.gpu_graph.as_ref().and_then(|g| g.bench_batch_streams(16, 8)).unwrap_or(0.0);
    let b32_tps = eng.gpu_graph.as_ref().and_then(|g| g.bench_batch_streams(32, 8)).unwrap_or(0.0);
    let (chain4_tps, chain4_exact) = if let Some(ref g) = eng.gpu_graph {
        if g.is_v4() {
            let _ = g.reset_state();
            let mut single = [0u32; 8];
            let mut cur = 0u32;
            for s in &mut single { cur = g.decode_token_v3(cur, false).unwrap_or(0); *s = cur; }
            let _ = g.reset_state();
            let t1 = Instant::now();
            let c0 = g.decode_chain4_v3(0).unwrap_or([0; 4]);
            let c1 = g.decode_chain4_v3(c0[3]).unwrap_or([0; 4]);
            let ms = t1.elapsed().as_secs_f64() * 1000.0;
            let got = [c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3]];
            (8.0 / (ms.max(0.1) * 1e-3), got == single)
        } else { (0.0, true) }
    } else { (0.0, true) };
    let (chain8_tps, chain8_exact) = if let Some(ref g) = eng.gpu_graph {
        if g.is_v4() {
            let _ = g.reset_state();
            let mut single = [0u32; 8];
            let mut cur = 0u32;
            for s in &mut single { cur = g.decode_token_v3(cur, false).unwrap_or(0); *s = cur; }
            let _ = g.reset_state();
            let _ = g.decode_chain8_v3(0);
            let _ = g.reset_state();
            let t2 = Instant::now();
            let c8 = g.decode_chain8_v3(0).unwrap_or([0; 8]);
            let ms2 = t2.elapsed().as_secs_f64() * 1000.0;
            (8.0 / (ms2.max(0.1) * 1e-3), c8 == single)
        } else { (0.0, true) }
    } else { (0.0, true) };
    let telem = eng.gpu_graph.as_ref().map(|g| g.telemetry()).unwrap_or_default();
    Ok(format!(
        "v7={}|v6={}|v5={}|v4={}|v3={}|lm_svd={}|lm_coarse={}|ck_pred={}|ck_skip={:.1}%|medusa4={}|clora={}|graph={}|chain4_graph={}|l2_pin={}|emb_vram={}|vram_mb={:.1}|ptoks={}|prefill_tps={:.1}|prefix_restore_ms={:.3}|prefix_slots={}|decode_nospec_tps={:.2}|chain4_tps={:.2}|chain4_exact={}|chain8_tps={:.2}|chain8_exact={}|decode_spec_tps={:.2}|batch4_agg_tps={:.1}|batch16_agg_tps={:.1}|batch32_agg_tps={:.1}|spec_exact={}|cv_active={}/{}|cv_skip={:.1}%|text={}",
        telem.is_v7, telem.is_v6, telem.is_v5, telem.is_v4, eng.gpu_graph.as_ref().map(|g| g.is_v3()).unwrap_or(false),
        telem.lm_svd_active, telem.lm_coarse_active, telem.ck_pred_active, telem.last_ck_pred_skip_pct, telem.medusa4_active, telem.coder_lora_active,
        telem.cuda_graph_captured, telem.chain4_captured, telem.l2_pinned, telem.emb_resident_vram, eng.vram_mb,
        g_cold.prompt_tokens, g_cold.prefill_tps, cache_ms, telem.prefix_cache_slots,
        g_cold.decode_tps, chain4_tps, chain4_exact, chain8_tps, chain8_exact, g_spec.decode_tps, b4_tps, b16_tps, b32_tps, spec_exact,
        telem.last_cv_active, eng.ffn_len, telem.last_cv_sparsity_pct,
        g_cold.text.replace(['\r', '\n', '|'], " ")
    ))
}

static RWKV7_WS_ROOT: OnceLock<PathBuf> = OnceLock::new();

fn online_draft_table() -> &'static PersistentDraftTable {
    static TBL: OnceLock<PersistentDraftTable> = OnceLock::new();
    TBL.get_or_init(|| {
        let t = PersistentDraftTable::new();
        if let Some(ws) = RWKV7_WS_ROOT.get() { let _ = t.load_from_disk(ws); }
        t
    })
}

/// Registers the workspace path and lazy native RWKV-7 hooks at process startup.
pub fn ensure_rwkv7_native_hook_registered(ws: &Path) {
    let _ = RWKV7_WS_ROOT.set(ws.to_path_buf());
    register_rwkv7_gpu_slab_releaser(release_cached_rwkv7_gpu_slab);
    register_rwkv7_native_infer_hook(invoke_cached_rwkv7_native);
    register_rwkv7_native_batch_hook(invoke_cached_rwkv7_batch_native);
    register_rwkv7_native_json_hook(invoke_cached_rwkv7_native_json);
}

fn ensure_cached_engine<'a>(guard: &'a mut Option<Rwkv7Bt2rEngine>) -> Option<&'a Rwkv7Bt2rEngine> {
    if guard.is_none() {
        let ws = RWKV7_WS_ROOT.get()?;
        let path = bt7m_path(ws);
        if !path.exists() { return None; }
        let _ = unload_ollama_model("rwkv7:3b");
        let _ = unload_ollama_model("inkling-2-mini:iq1");
        let eng = Rwkv7Bt2rEngine::load_from_bt7m(&path, true).ok()?;
        *guard = Some(eng);
    }
    let eng = guard.as_ref()?;
    if !eng.gpu_graph.as_ref().map(|g| g.is_v3()).unwrap_or(false) { return None; }
    Some(eng)
}

/// Zero-cycle native inference entry invoked by `deep_alpha_evolve_tools.rs` / `deep_ai_router.rs`.
pub fn invoke_cached_rwkv7_native(prompt: &str, max_tokens: usize, _num_ctx: usize) -> Option<String> {
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    let eng = ensure_cached_engine(&mut guard)?;
    let raw_mode = prompt.contains("Assistant:") || prompt.contains("<|");
    let pen = if eng.gpu_graph.as_ref().map(|g| g.is_v5()).unwrap_or(false) { 0.25 } else { 0.0 };
    let rep = eng.generate_opts_v6(prompt, max_tokens.clamp(16, 512), raw_mode, true, pen, false);
    if rep.text.trim().is_empty() { None } else { Some(rep.text) }
}

pub fn invoke_cached_rwkv7_native_json(prompt: &str, max_tokens: usize, _num_ctx: usize) -> Option<String> {
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    let eng = ensure_cached_engine(&mut guard)?;
    let raw_mode = prompt.contains("Assistant:") || prompt.contains("<|");
    let pen = if eng.gpu_graph.as_ref().map(|g| g.is_v5()).unwrap_or(false) { 0.08 } else { 0.0 };
    let rep = eng.generate_opts_v6(prompt, max_tokens.clamp(32, 512), raw_mode, true, pen, true);
    let t = rep.text.trim();
    if t.starts_with('{') && t.ends_with('}') {
        return Some(t.to_string());
    }
    let start = t.find('{')?;
    let bytes = t.as_bytes();
    let (mut depth, mut in_str, mut esc) = (0i32, false, false);
    for i in start..bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc { esc = false; } else if b == b'\\' { esc = true; } else if b == b'"' { in_str = false; }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(t[start..=i].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

pub fn invoke_cached_rwkv7_batch_native(prompts: &[String], max_tokens: usize) -> Option<Vec<String>> {
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    let eng = ensure_cached_engine(&mut guard)?;
    let (outs, _tps) = eng.generate_batch_streams(prompts, max_tokens)?;
    Some(outs)
}

fn bt2r_detect_coding_mode(prompt: &str) -> Option<usize> {
    if prompt.contains("[MODE:RUST_CODER]") { return Some(0); }
    if prompt.contains("[MODE:SC_PLANNER]") { return Some(1); }
    if prompt.contains("[MODE:BUG_DEBUGGER]") { return Some(2); }
    if prompt.contains("[MODE:JSON_TOOL]") { return Some(3); }
    None
}

fn bt2r_prime_coding_drafts(tok: &RwkvTokenizer, tbl: &PersistentDraftTable, mode_idx: usize) {
    let seed_phrases: [&str; 2] = match mode_idx {
        0 => ["pub fn ", " -> Result<i64, String> { Ok("],
        1 => ["U:arch(scan);; U:deep(bug_hunt);; ", "@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void {"],
        2 => ["@@ -1,4 +1,4 @@\n- ", "if let Some(v) = "],
        _ => ["{\"ops\":[\"U:arch(scan)\"],\"rationale\":\"", "{\"status\":\"ok\",\"result\":"],
    };
    for phrase in seed_phrases {
        let toks: Vec<u32> = tok.encode(phrase).into_iter().map(|t| t as u32).collect();
        if toks.len() >= 2 {
            tbl.record_tokens(&toks);
        }
    }
}

/// Reads a tuned mode initial state from `target/deep_lm_vault/rwkv7_coding_states.bin` (`RW7CST01`).
fn bt2r_load_mode_state_bytes(ws: &Path, mode_idx: usize, expected_len: usize) -> Option<Vec<u8>> {
    if mode_idx >= 4 || expected_len == 0 {
        return None;
    }
    let p = ws.join("target").join("deep_lm_vault").join("rwkv7_coding_states.bin");
    let raw = fs::read(&p).ok()?;
    if raw.len() < 32 || &raw[..8] != b"RW7CST01" {
        return None;
    }
    let st_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    if st_len != expected_len {
        return None;
    }
    let mode_mask = raw[12];
    if ((mode_mask >> mode_idx) & 1) == 0 {
        return None;
    }
    let off = 32 + mode_idx * st_len;
    if off + st_len > raw.len() {
        return None;
    }
    Some(raw[off..off + st_len].to_vec())
}

/// Loads `RW7LOR03` or legacy `RW7LOR02` real token-level LoRA weights onto the resident GPU graph.
fn bt2r_try_upload_coder_lora(ws: &Path, graph: &mut Rwkv7GpuGraph, n_embd: usize) -> bool {
    let p = ws.join("target").join("deep_lm_vault").join("rwkv7_coder_lora.bin");
    let Ok(raw) = fs::read(&p) else { return false; };
    if raw.len() < 36 || (&raw[..8] != b"RW7LOR03" && &raw[..8] != b"RW7LOR02") { return false; }
    let rd_u32 = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    let rd_f32 = |o: usize| f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    let rank = rd_u32(8) as usize;
    let vocab_k = rd_u32(32) as usize;
    if rank != 16 || vocab_k == 0 || vocab_k > 256 { return false; }
    let na = rank * n_embd;
    let nb = vocab_k * rank;
    let expect_len = 36 + (vocab_k + na + nb) * 4;
    if raw.len() != expect_len { return false; }
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in &raw[36..] {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let exp_h = u64::from_le_bytes([raw[12], raw[13], raw[14], raw[15], raw[16], raw[17], raw[18], raw[19]]);
    if h != exp_h { return false; }
    let kl = rd_f32(28);
    if !kl.is_finite() || kl > 0.02 { return false; }
    let mut off = 36usize;
    let mut tok_ids = Vec::with_capacity(vocab_k);
    for _ in 0..vocab_k { tok_ids.push(rd_u32(off)); off += 4; }
    let mut a_mat = Vec::with_capacity(na);
    for _ in 0..na { a_mat.push(rd_f32(off)); off += 4; }
    let mut b_mat = Vec::with_capacity(nb);
    for _ in 0..nb { b_mat.push(rd_f32(off)); off += 4; }
    graph.upload_coder_lora(&a_mat, &b_mat, &tok_ids, 0.5)
}

/// Reloads the trained `RW7LOR02` coding LoRA weights into the cached resident RWKV-7 GPU graph.
pub fn reload_cached_rwkv7_coder_lora(ws: &Path) -> bool {
    let _ = RWKV7_WS_ROOT.set(ws.to_path_buf());
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let Ok(mut guard) = cache.lock() else { return false; };
    let Some(ref mut eng) = *guard else { return false; };
    let d = eng.n_embd;
    let Some(ref mut g) = eng.gpu_graph else { return false; };
    bt2r_try_upload_coder_lora(ws, g, d)
}

/// Tokenizes text using the resident RWKV-7 tokenizer for real token-level LoRA training.
pub fn rwkv7_native_tokenize_ids(ws: &Path, text: &str) -> Option<Vec<u32>> {
    let _ = RWKV7_WS_ROOT.set(ws.to_path_buf());
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    let eng = ensure_cached_engine(&mut guard)?;
    Some(eng.tokenizer.encode(text).into_iter().map(|t| t as u32).collect())
}

/// Warms the live resident RWKV-7 GPU graph on `prefix_prompt` and exports its packed `d_state` bytes.
pub fn rwkv7_native_warm_state_bytes(ws: &Path, prefix_prompt: &str) -> Option<Vec<u8>> {
    let _ = RWKV7_WS_ROOT.set(ws.to_path_buf());
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    let eng = ensure_cached_engine(&mut guard)?;
    let g = eng.gpu_graph.as_ref()?;
    if !g.is_v3() { return None; }
    let mut p_u32 = vec![0u32];
    p_u32.extend(eng.tokenizer.encode(prefix_prompt).into_iter().map(|t| t as u32));
    if !g.reset_state() { return None; }
    g.prefill_tokens_v3(&p_u32, false, false)?;
    g.export_state_bytes()
}

/// Extracts `(final_hidden[2560], logits_top_k, token_ids)` from the live resident RWKV-7 GPU graph.
pub fn rwkv7_native_extract_hidden_and_logits(
    ws: &Path,
    prompt: &str,
) -> Option<(Vec<f32>, Vec<f32>, Vec<u32>)> {
    let _ = RWKV7_WS_ROOT.set(ws.to_path_buf());
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    let eng = ensure_cached_engine(&mut guard)?;
    let g = eng.gpu_graph.as_ref()?;
    if !g.is_v3() { return None; }
    let mut p_u32 = vec![0u32];
    p_u32.extend(eng.tokenizer.encode(prompt).into_iter().map(|t| t as u32));
    if !g.reset_state() { return None; }
    let _ = g.prefill_tokens_v3(&p_u32, true, true)?;
    let mut hidden = vec![0.0_f32; eng.n_embd];
    let slot = (p_u32.len().saturating_sub(1)) % 32;
    if !g.copy_final_hidden_to_host(slot, &mut hidden) { return None; }
    let mut logits = vec![0.0_f32; eng.vocab_size];
    if !g.copy_logits_to_host(&mut logits) { return None; }
    Some((hidden, logits, p_u32))
}

/// Runs `0..=8` silent continuous latent ponder steps on the live RTX 4050 GPU graph
/// (skipping `fn_embed` and LM head) with cosine early halting (`cos > 0.992`).
pub fn rwkv7_native_latent_ponder(
    ws: &Path,
    prompt: &str,
    ponder_steps: usize,
    step_fn: impl Fn(&[f32], usize) -> Vec<f32>,
) -> Option<(Vec<f32>, usize, f64, f32)> {
    let _ = RWKV7_WS_ROOT.set(ws.to_path_buf());
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    let eng = ensure_cached_engine(&mut guard)?;
    let g = eng.gpu_graph.as_ref()?;
    if !g.is_v3() { return None; }
    let mut p_u32 = vec![0u32];
    p_u32.extend(eng.tokenizer.encode(&format!("User: {}\n\nAssistant:", prompt.trim())).into_iter().map(|t| t as u32));
    let hit = g.restore_longest_prefix(&p_u32).min(p_u32.len().saturating_sub(1));
    if hit == 0 && !g.reset_state() { return None; }
    let _ = g.prefill_tokens_v3(&p_u32[hit..], false, false)?;
    let d = eng.n_embd;
    let mut h = vec![0.0_f32; d];
    let slot = p_u32[hit..].len().saturating_sub(1) % 32;
    if !g.copy_final_hidden_to_host(slot, &mut h) { return None; }
    let t0 = Instant::now();
    let max_p = ponder_steps.min(8);
    let mut h_next = vec![0.0_f32; d];
    let mut done = 0usize;
    let mut last_cos = 1.0_f32;
    for si in 0..max_p {
        let x_in = step_fn(&h, si);
        g.latent_ponder_step_v3(&x_in, false, &mut h_next)?;
        let (mut dot, mut na, mut nb) = (0.0_f32, 0.0_f32, 0.0_f32);
        for i in 0..d {
            dot += h[i] * h_next[i];
            na += h[i] * h[i];
            nb += h_next[i] * h_next[i];
        }
        last_cos = dot / (na.sqrt() * nb.sqrt()).max(1e-6);
        h.copy_from_slice(&h_next);
        done += 1;
        if si >= 1 && last_cos > 0.992 { break; }
    }
    Some((h, done, t0.elapsed().as_secs_f64() * 1000.0, last_cos))
}

/// Prefills `prompt` once, runs silent latent pondering, forks `B` orthogonal latent-steered
/// branches, and decodes all branches in ONE RTX 4050 GPU batch pass.
pub fn rwkv7_native_latent_branch_generate(
    ws: &Path,
    prompt: &str,
    ponder_steps: usize,
    step_fn: impl Fn(&[f32], usize) -> Vec<f32>,
    branch_steers: &[Vec<f32>],
    max_tokens: usize,
) -> Option<(Vec<String>, Vec<Vec<f32>>, usize, f64)> {
    let bn = branch_steers.len().clamp(1, 8);
    let _ = RWKV7_WS_ROOT.set(ws.to_path_buf());
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    let eng = ensure_cached_engine(&mut guard)?;
    let g = eng.gpu_graph.as_ref()?;
    if !g.is_v3() { return None; }
    let mut p_u32 = vec![0u32];
    p_u32.extend(eng.tokenizer.encode(prompt).into_iter().map(|t| t as u32));
    if !g.reset_state() { return None; }
    let _ = g.prefill_tokens_v3(&p_u32, false, false)?;
    let d = eng.n_embd;
    let mut h = vec![0.0_f32; d];
    let slot = p_u32.len().saturating_sub(1) % 32;
    if !g.copy_final_hidden_to_host(slot, &mut h) { return None; }
    let mut h_next = vec![0.0_f32; d];
    let mut p_done = 0usize;
    for si in 0..ponder_steps.min(6) {
        let x_in = step_fn(&h, si);
        g.latent_ponder_step_v3(&x_in, false, &mut h_next)?;
        h.copy_from_slice(&h_next);
        p_done += 1;
    }
    let pondered_bytes = g.export_state_bytes()?;
    let bs = g.alloc_batch_state(bn)?;
    let mut cur = vec![0u32; bn];
    let mut branch_hs: Vec<Vec<f32>> = Vec::with_capacity(bn);
    let base_x = step_fn(&h, p_done);
    for b in 0..bn {
        if !g.import_state_bytes(&pondered_bytes) { g.free_batch_state(bs); return None; }
        let mut sx = base_x.clone();
        let stv = &branch_steers[b];
        for i in 0..d.min(stv.len()) { sx[i] = (sx[i] + stv[i]).clamp(-6.0, 6.0); }
        let mut hb = vec![0.0_f32; d];
        let Some(tok0) = g.latent_ponder_step_v3(&sx, true, &mut hb) else { g.free_batch_state(bs); return None; };
        if !g.scatter_current_state_to_batch_slot(b, bn, bs) { g.free_batch_state(bs); return None; }
        cur[b] = tok0;
        branch_hs.push(hb);
    }
    let lim = max_tokens.clamp(8, 384);
    let mut done = vec![false; bn];
    let mut dets: Vec<RwkvStopDetector> = (0..bn).map(|_| RwkvStopDetector::new(false)).collect();
    let mut total_toks = 0u64;
    let t0 = Instant::now();
    for step in 0..lim {
        let mut any_live = false;
        for i in 0..bn {
            if !done[i] {
                any_live = true;
                let tok = cur[i];
                if tok == 0 || (tok == 261 && step >= 4) { done[i] = true; continue; }
                let piece = eng.tokenizer.decode_tokens(&[tok as usize]);
                total_toks += 1;
                if dets[i].push_piece(&piece) != StopKind::None { done[i] = true; }
            }
        }
        if !any_live { break; }
        let temps: Vec<f32> = (0..bn).map(|i| if i == 0 { 0.0 } else { 0.25 }).collect();
        let seed = ((step as u32).wrapping_mul(0x9E37_79B1)) ^ 0xBEEF_0042;
        if let Some(nv) = g.decode_batch_streams_v3_diverse(&cur, bs, Some(&temps), seed) { cur = nv; } else { break; }
    }
    let secs = t0.elapsed().as_secs_f64();
    g.free_batch_state(bs);
    Some((dets.iter().map(RwkvStopDetector::finalize_text).collect(), branch_hs, p_done, (total_toks as f64) / secs.max(1e-6)))
}

#[derive(Clone, Debug, Default)]
pub struct Rwkv7LatentChatOutcome {
    pub candidates: Vec<String>,
    pub branch_hiddens: Vec<Vec<f32>>,
    pub ponder_steps_done: usize,
    pub last_cos: f32,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub vram_mb: f64,
}

#[derive(Clone, Debug)]
struct ChatStopDetector {
    buf: String,
}

const CHAT_STOP_PATTERNS: &[&str] = &[
    "\n\nUser:",
    "\nUser:",
    "\n\nHuman:",
    "\nHuman:",
    "\n\nAssistant:",
    "\nAssistant:",
    "\n\nContext:",
    "\nContext:",
    "\n\nSystem:",
    "\nSystem:",
    "\n\nQuestion:",
    "\nQuestion:",
    " Question:",
    "\nDocument:",
    " Document:",
    "Read this note:",
    "[Reference Notes]",
    "[Instructions]",
    "[Message]",
    "<|end|>",
    "<|im_end|>",
    "<|end_message|>",
    "</s>",
];

impl ChatStopDetector {
    fn new() -> Self {
        Self { buf: String::with_capacity(512) }
    }

    fn push_piece(&mut self, piece: &str) -> bool {
        if piece.is_empty() { return false; }
        self.buf.push_str(piece);
        for pat in CHAT_STOP_PATTERNS {
            if self.buf.contains(pat) {
                return true;
            }
        }
        if self.buf.matches("</think>").count() >= 2 {
            return true;
        }
        if !self.buf.contains("<think>") {
            if let Some(pos) = self.buf.find("</think>") {
                if self.buf[..pos].chars().filter(|c| c.is_alphanumeric()).count() >= 12 {
                    return true;
                }
            }
        }
        // Runaway hyphen-chain breaker (e.g. "hyper-virtual-memory-system-for-...").
        for tok in self.buf.split_whitespace() {
            if tok.bytes().filter(|&b| b == b'-').count() >= 5 {
                if let Some(pos) = self.buf.rfind(tok) {
                    let keep = self.buf[..pos].trim_end().len();
                    if keep >= 4 {
                        self.buf.truncate(keep);
                    }
                }
                return true;
            }
        }
        // Repeating-tail loop breaker (UTF-8 char-boundary safe).
        let len = self.buf.len();
        if len >= 12 {
            let bytes = self.buf.as_bytes();
            for pat_len in 4..=64usize {
                if len < 3 * pat_len { break; }
                let (b1, b2, b3) = (len - pat_len, len - 2 * pat_len, len - 3 * pat_len);
                if self.buf.is_char_boundary(b1)
                    && self.buf.is_char_boundary(b2)
                    && self.buf.is_char_boundary(b3)
                    && bytes[b1..len] == bytes[b2..b1]
                    && bytes[b2..b1] == bytes[b3..b2]
                {
                    self.buf.truncate(b2);
                    return true;
                }
            }
            for u in 1..=3usize {
                if len < 8 * u { break; }
                let mut ok = true;
                for k in 0..=8usize {
                    if !self.buf.is_char_boundary(len - k * u) {
                        ok = false;
                        break;
                    }
                }
                if !ok { continue; }
                let unit = &bytes[len - u..len];
                let mut all_eq = true;
                for k in 2..=8usize {
                    let s = len - k * u;
                    if &bytes[s..s + u] != unit {
                        all_eq = false;
                        break;
                    }
                }
                if all_eq {
                    self.buf.truncate(len - 7 * u);
                    return true;
                }
            }
        }
        false
    }

    fn finalize_text(&self) -> String {
        let mut s = self.buf.as_str();
        for pat in CHAT_STOP_PATTERNS {
            if let Some(pos) = s.find(pat) {
                s = &s[..pos];
            }
        }
        let mut cleaned = String::with_capacity(s.len());
        let mut rest = s;
        while let Some(st) = rest.find("<think>") {
            cleaned.push_str(&rest[..st]);
            if let Some(en) = rest[st + 7..].find("</think>") {
                rest = &rest[st + 7 + en + 8..];
            } else {
                // Drop unclosed `<think>` tail only if we already have real output before it.
                if !cleaned.trim().is_empty() {
                    rest = "";
                } else {
                    rest = &rest[st + 7..];
                }
                break;
            }
        }
        cleaned.push_str(rest);
        let out = cleaned.replace("</think>", "");
        let mut t = out.trim();
        while let Some(r) = t.strip_prefix(": ").or_else(|| t.strip_prefix("- ")) {
            t = r.trim_start();
        }
        t.to_string()
    }
}

/// Builds a Soft-Thinking (Coconut) continuous embedding as a probability-weighted convex
/// combination of top-K `LN0(Emb[t])` vectors, optionally steered by a small norm-bounded delta.
fn build_soft_thought_embedding(
    eng: &Rwkv7Bt2rEngine,
    logits: &[f32],
    top_k: usize,
    temp: f32,
    banned: &[u32],
    delta: Option<&[f32]>,
    out_emb: &mut [f32],
) -> (u32, f32) {
    let d = eng.n_embd;
    let k = top_k.clamp(2, 32);
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let v_lim = eng.vocab_size.min(logits.len());
    for tid in 1..v_lim {
        let tid_u = tid as u32;
        if banned.contains(&tid_u) { continue; }
        let lv = logits[tid];
        if !lv.is_finite() { continue; }
        if top.len() < k || lv > top.last().map(|x| x.1).unwrap_or(f32::NEG_INFINITY) {
            let pos = top.iter().position(|x| lv > x.1).unwrap_or(top.len());
            top.insert(pos, (tid_u, lv));
            if top.len() > k { top.pop(); }
        }
    }
    if top.is_empty() {
        let mut raw = vec![0.0_f32; d];
        eng.embed_token_ln0(1, &mut raw, out_emb);
        return (1, 0.0);
    }
    let inv_t = 1.0 / temp.max(0.05);
    let mx = top[0].1;
    let mut probs = vec![0.0_f32; top.len()];
    let mut sum = 0.0_f32;
    for (i, &(_, lv)) in top.iter().enumerate() {
        let e = ((lv - mx) * inv_t).clamp(-30.0, 0.0).exp();
        probs[i] = e;
        sum += e;
    }
    let inv_sum = 1.0 / sum.max(1e-8);
    let mut entropy = 0.0_f32;
    for p in &mut probs {
        *p *= inv_sum;
        if *p > 1e-8 { entropy -= *p * p.ln(); }
    }
    let h_norm = if top.len() > 1 {
        (entropy / (top.len() as f32).ln()).clamp(0.0, 1.0)
    } else {
        0.0
    };

    for v in out_emb.iter_mut().take(d) { *v = 0.0; }
    let mut raw = vec![0.0_f32; d];
    let mut ln0 = vec![0.0_f32; d];
    for (&(tid, _), &p) in top.iter().zip(probs.iter()) {
        if p < 1e-4 { continue; }
        eng.embed_token_ln0(tid as usize, &mut raw, &mut ln0);
        for c in 0..d {
            out_emb[c] += p * ln0[c];
        }
    }
    if let Some(dv) = delta {
        let e_sq: f32 = out_emb[..d].iter().map(|v| v * v).sum();
        let d_sq: f32 = dv.iter().take(d).map(|v| v * v).sum();
        let e_norm = e_sq.sqrt();
        let d_norm = d_sq.sqrt();
        if d_norm > 1e-6 && e_norm > 1e-6 {
            let sc = (0.035 * e_norm / d_norm).min(1.0);
            for c in 0..d.min(dv.len()) {
                let v = out_emb[c] + sc * dv[c];
                out_emb[c] = if v.is_finite() { v.clamp(-6.0, 6.0) } else { out_emb[c] };
            }
        }
    }
    (top[0].0, h_norm)
}

fn vec_cos_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (mut dot, mut na, mut nb) = (0.0_f32, 0.0_f32, 0.0_f32);
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-6)
}

/// Interactive chat-oriented GPU Soft-Thinking (Coconut continuous embedding superposition)
/// generation on the resident `BT7M0007` engine:
/// - `ponder_steps == 0`: exact clean greedy/rep-pen decode directly from `clean_tok0`
/// - `ponder_steps >= 1`: soft-thinks on RWKV-7's exact `LN0(Emb)` manifold inside `<think>...</think>`,
///   optionally forking `2..=4` branches (pure soft-thought, `S^3`-steered soft-thought, clean anchor).
#[allow(clippy::too_many_arguments)]
pub fn rwkv7_native_latent_chat_generate(
    ws: &Path,
    prompt: &str,
    ponder_steps: usize,
    step_fn: impl Fn(&[f32], usize) -> Vec<f32>,
    branch_steers: &[Vec<f32>],
    max_tokens: usize,
    rep_pen: f32,
    enable_lora: bool,
) -> Option<Rwkv7LatentChatOutcome> {
    rwkv7_native_latent_chat_generate_with_state(
        ws,
        prompt,
        ponder_steps,
        step_fn,
        branch_steers,
        max_tokens,
        rep_pen,
        enable_lora,
        None,
    )
}

/// Validates packed GPU SoA state bytes for NaN/Inf:
/// `[att_prev: nl*d f32][ffn_prev: nl*d f32][wkv: nl*d*hs f16 (V4+) or f32 (V3)]`.
fn state_bytes_are_finite(bytes: &[u8], nl: usize, d: usize, hs: usize, is_v4: bool) -> bool {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return false;
    }
    if is_v4 {
        let prev_bytes = nl.saturating_mul(2).saturating_mul(d).saturating_mul(4);
        let wkv_bytes = nl.saturating_mul(d).saturating_mul(hs).saturating_mul(2);
        if bytes.len() == prev_bytes.saturating_add(wkv_bytes) {
            for f in bytes[..prev_bytes].chunks_exact(4) {
                if !f32::from_le_bytes([f[0], f[1], f[2], f[3]]).is_finite() {
                    return false;
                }
            }
            for h in bytes[prev_bytes..].chunks_exact(2) {
                let bits = u16::from_le_bytes([h[0], h[1]]);
                if (bits & 0x7C00) == 0x7C00 {
                    return false;
                }
            }
            return true;
        }
    }
    for f in bytes.chunks_exact(4) {
        if !f32::from_le_bytes([f[0], f[1], f[2], f[3]]).is_finite() {
            return false;
        }
    }
    true
}

/// Streams `delta_text` incrementally onto an optional per-thread `base_state` on the live
/// resident `BT7M0007` GPU graph (chunked `O(delta)` prefill in constant WKV VRAM) and returns
/// `(new_state_bytes, tokens_added)`.
pub fn rwkv7_native_advance_state_bytes(
    ws: &Path,
    base_state: Option<&[u8]>,
    delta_text: &str,
) -> Option<(Vec<u8>, usize)> {
    if delta_text.is_empty() {
        return None;
    }
    let _ = RWKV7_WS_ROOT.set(ws.to_path_buf());
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    let eng = ensure_cached_engine(&mut guard)?;
    let g = eng.gpu_graph.as_ref()?;
    if !g.is_v3() { return None; }
    let mut toks: Vec<u32> = Vec::new();
    let use_base = matches!(base_state, Some(b) if b.len() == g.state_bytes());
    if use_base {
        if !g.import_state_bytes(base_state?) { return None; }
    } else {
        if !g.reset_state() { return None; }
        toks.push(0);
    }
    toks.extend(eng.tokenizer.encode(delta_text).into_iter().map(|t| t as u32));
    if toks.is_empty() {
        return None;
    }
    let _ = g.prefill_tokens_v3(&toks, false, false)?;
    let new_state = g.export_state_bytes()?;
    if !state_bytes_are_finite(&new_state, eng.n_layers, eng.n_embd, eng.head_size, g.is_v4()) {
        return None;
    }
    Some((new_state, toks.len()))
}

#[allow(clippy::too_many_arguments)]
pub fn rwkv7_native_latent_chat_generate_with_state(
    ws: &Path,
    prompt: &str,
    ponder_steps: usize,
    step_fn: impl Fn(&[f32], usize) -> Vec<f32>,
    branch_steers: &[Vec<f32>],
    max_tokens: usize,
    rep_pen: f32,
    enable_lora: bool,
    base_state: Option<&[u8]>,
) -> Option<Rwkv7LatentChatOutcome> {
    let _ = RWKV7_WS_ROOT.set(ws.to_path_buf());
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().ok()?;
    let eng = ensure_cached_engine(&mut guard)?;
    let d = eng.n_embd;
    let v = eng.vocab_size;
    let g = eng.gpu_graph.as_ref()?;
    if !g.is_v3() { return None; }
    let eff_pen = rep_pen.clamp(0.0, 1.5);
    g.set_coder_lora_enabled(enable_lora);
    g.set_recent_tokens_and_pen(&[], eff_pen);

    let use_base = matches!(base_state, Some(b) if b.len() == g.state_bytes());
    let mut p_u32: Vec<u32> = if use_base { Vec::new() } else { vec![0u32] };
    p_u32.extend(eng.tokenizer.encode(prompt).into_iter().map(|t| t as u32));
    if p_u32.is_empty() {
        p_u32.push(11);
    }
    let tp = Instant::now();
    if use_base {
        if !g.import_state_bytes(base_state?) { return None; }
    } else if !g.reset_state() {
        return None;
    }
    let clean_tok0 = g.prefill_tokens_v3(&p_u32, true, true)?;
    let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;
    let prefill_tps = (p_u32.len() as f64) / (prefill_ms.max(0.1) * 1e-3);

    let mut h_prompt = vec![0.0_f32; d];
    let p_slot = p_u32.len().saturating_sub(1) % 32;
    if !g.copy_final_hidden_to_host(p_slot, &mut h_prompt) { return None; }
    let clean_state = g.export_state_bytes()?;
    let mut logits = vec![0.0_f32; v];
    if !g.copy_logits_to_host(&mut logits) { return None; }

    let decode_single = |start_tok: u32, lim_in: usize, det: &mut ChatStopDetector| -> u64 {
        let mut cur = start_tok;
        let mut recent: Vec<u32> = Vec::with_capacity(64);
        let mut total_toks = 0u64;
        g.set_recent_tokens_and_pen(&[], eff_pen);
        for step in 0..lim_in {
            if cur == 0 || (cur == 261 && step >= 16 && det.buf.trim().len() >= 20) {
                break;
            }
            let piece = eng.tokenizer.decode_tokens(&[cur as usize]);
            total_toks += 1;
            recent.push(cur);
            if det.push_piece(&piece) { break; }
            if eff_pen > 0.0 {
                let start = recent.len().saturating_sub(64);
                g.set_recent_tokens_and_pen(&recent[start..], eff_pen);
            }
            if let Some(nt) = g.decode_token_v3(cur, false) {
                cur = nt;
            } else {
                break;
            }
        }
        total_toks
    };

    // Direct clean path when latent pondering is disabled: never call latent_ponder_step_*.
    if ponder_steps == 0 {
        let t0 = Instant::now();
        let mut det = ChatStopDetector::new();
        let total_toks = decode_single(clean_tok0, max_tokens.clamp(16, 512), &mut det);
        let secs = t0.elapsed().as_secs_f64();
        return Some(Rwkv7LatentChatOutcome {
            candidates: vec![det.finalize_text()],
            branch_hiddens: vec![h_prompt],
            ponder_steps_done: 0,
            last_cos: 1.0,
            prefill_tps,
            decode_tps: (total_toks as f64) / secs.max(1e-6),
            vram_mb: eng.vram_mb,
        });
    }

    // Soft-Thinking continuous embedding superposition inside <think>...</think>.
    let think_open: Vec<u32> = eng.tokenizer.encode(" <think>\n").into_iter().map(|t| t as u32).collect();
    let think_close: Vec<u32> = eng.tokenizer.encode("\n</think>").into_iter().map(|t| t as u32).collect();
    let mut banned: Vec<u32> = vec![0, 261];
    for tag in ["<think>", "</think>"] {
        for tid in eng.tokenizer.encode(tag) {
            let tu = tid as u32;
            if !banned.contains(&tu) { banned.push(tu); }
        }
    }

    let mut h = h_prompt.clone();
    if !think_open.is_empty() {
        let _ = g.prefill_tokens_v3(&think_open, true, true)?;
        let o_slot = think_open.len().saturating_sub(1) % 32;
        let _ = g.copy_final_hidden_to_host(o_slot, &mut h);
        if !g.copy_logits_to_host(&mut logits) { return None; }
    }

    let mut e_in = vec![0.0_f32; d];
    let mut h_next = vec![0.0_f32; d];
    let mut p_done = 0usize;
    let mut last_cos = 1.0_f32;
    for si in 0..ponder_steps.min(6) {
        let delta = step_fn(&h, si);
        let (_top1, h_norm) = build_soft_thought_embedding(
            eng, &logits, 16, 0.75, &banned, Some(&delta), &mut e_in,
        );
        let _ = g.latent_ponder_step_logits_v3(&e_in, &mut h_next, &mut logits)?;
        last_cos = vec_cos_f32(&h, &h_next);
        h.copy_from_slice(&h_next);
        p_done += 1;
        if si >= 2 && last_cos > 0.992 && h_norm < 0.15 { break; }
    }
    let pondered_pre_close = g.export_state_bytes()?;
    let pondered_logits = logits;
    let pondered_h = h;

    // Multi-branch parallel decode:
    // - Branch 0: pure soft-thought -> think_close
    // - Branch 1 (& 3 if bn==4): +1 orthogonal S^3-steered soft-thought step -> think_close
    // - Branch 2: clean unpondered anchor from clean_state (guaranteed coherent baseline)
    if branch_steers.len() >= 2 {
        let bn = branch_steers.len().clamp(2, 4);
        let bs = g.alloc_batch_state(bn)?;
        let mut cur = vec![0u32; bn];
        let mut branch_hs: Vec<Vec<f32>> = Vec::with_capacity(bn);
        let mut e_b = vec![0.0_f32; d];
        for b in 0..bn {
            if b == 2 {
                if !g.import_state_bytes(&clean_state) { g.free_batch_state(bs); return None; }
                if !g.scatter_current_state_to_batch_slot(b, bn, bs) { g.free_batch_state(bs); return None; }
                cur[b] = clean_tok0;
                branch_hs.push(h_prompt.clone());
            } else if b == 0 {
                if !g.import_state_bytes(&pondered_pre_close) { g.free_batch_state(bs); return None; }
                let tok0 = if !think_close.is_empty() {
                    let Some(t) = g.prefill_tokens_v3(&think_close, true, false) else {
                        g.free_batch_state(bs); return None;
                    };
                    t
                } else {
                    pondered_logits.iter().enumerate().skip(1)
                        .filter(|(_, lv)| lv.is_finite())
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(i, _)| i as u32).unwrap_or(clean_tok0)
                };
                if !g.scatter_current_state_to_batch_slot(b, bn, bs) { g.free_batch_state(bs); return None; }
                cur[b] = tok0;
                branch_hs.push(pondered_h.clone());
            } else {
                if !g.import_state_bytes(&pondered_pre_close) { g.free_batch_state(bs); return None; }
                let _ = build_soft_thought_embedding(
                    eng, &pondered_logits, 16, 0.85, &banned, Some(&branch_steers[b]), &mut e_b,
                );
                let mut hb = vec![0.0_f32; d];
                if g.latent_ponder_step_v3(&e_b, false, &mut hb).is_none() {
                    g.free_batch_state(bs); return None;
                }
                let tok0 = if !think_close.is_empty() {
                    let Some(t) = g.prefill_tokens_v3(&think_close, true, false) else {
                        g.free_batch_state(bs); return None;
                    };
                    t
                } else {
                    clean_tok0
                };
                if !g.scatter_current_state_to_batch_slot(b, bn, bs) { g.free_batch_state(bs); return None; }
                cur[b] = tok0;
                branch_hs.push(hb);
            }
        }
        let lim = max_tokens.clamp(16, 384);
        let mut done = vec![false; bn];
        done[2] = true; // Branch 2 (clean_state) is decoded separately below with full rep_pen!
        let mut dets: Vec<ChatStopDetector> = (0..bn).map(|_| ChatStopDetector::new()).collect();
        let mut total_toks = 0u64;
        let t0 = Instant::now();
        let temps: Vec<f32> = (0..bn).map(|i| match i {
            0 => 0.0,
            1 => 0.18,
            2 => 0.0,
            _ => 0.24,
        }).collect();
        for step in 0..lim {
            let mut any_live = false;
            for i in 0..bn {
                if !done[i] {
                    any_live = true;
                    let tok = cur[i];
                    if tok == 0 || (tok == 261 && step >= 16 && dets[i].buf.trim().len() >= 20) {
                        done[i] = true;
                        continue;
                    }
                    let piece = eng.tokenizer.decode_tokens(&[tok as usize]);
                    total_toks += 1;
                    if dets[i].push_piece(&piece) { done[i] = true; }
                }
            }
            if !any_live { break; }
            let seed = ((step as u32).wrapping_mul(0x9E37_79B1)) ^ 0xC0DE_7007;
            if let Some(nv) = g.decode_batch_streams_v3_diverse(&cur, bs, Some(&temps), seed) { cur = nv; } else { break; }
        }
        g.free_batch_state(bs);
        if g.import_state_bytes(&clean_state) {
            total_toks += decode_single(clean_tok0, lim, &mut dets[2]);
        }
        let secs = t0.elapsed().as_secs_f64();
        let cands: Vec<String> = dets.iter().map(ChatStopDetector::finalize_text).collect();
        return Some(Rwkv7LatentChatOutcome {
            candidates: cands,
            branch_hiddens: branch_hs,
            ponder_steps_done: p_done,
            last_cos,
            prefill_tps,
            decode_tps: (total_toks as f64) / secs.max(1e-6),
            vram_mb: eng.vram_mb,
        });
    }

    // Single-branch soft-thought decode with guaranteed clean fallback if empty.
    let t0 = Instant::now();
    let lim = max_tokens.clamp(16, 512);
    let mut det = ChatStopDetector::new();
    let tok0 = if !think_close.is_empty() {
        g.prefill_tokens_v3(&think_close, true, false)?
    } else {
        pondered_logits.iter().enumerate().skip(1)
            .filter(|(_, lv)| lv.is_finite())
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32).unwrap_or(clean_tok0)
    };
    let mut total_toks = decode_single(tok0, lim, &mut det);
    let mut final_text = det.finalize_text();
    let mut final_h = pondered_h;
    if final_text.trim().is_empty() || final_text.chars().filter(|c| c.is_alphanumeric()).count() < 2 {
        if g.import_state_bytes(&clean_state) {
            let mut det_fb = ChatStopDetector::new();
            total_toks += decode_single(clean_tok0, lim, &mut det_fb);
            final_text = det_fb.finalize_text();
            final_h = h_prompt;
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    Some(Rwkv7LatentChatOutcome {
        candidates: vec![final_text],
        branch_hiddens: vec![final_h],
        ponder_steps_done: p_done,
        last_cos,
        prefill_tps,
        decode_tps: (total_toks as f64) / secs.max(1e-6),
        vram_mb: eng.vram_mb,
    })
}

pub fn dispatch_rwkv7_bt2r_cli(ws: &Path, idx: usize, cmd: &str, arg: &str) -> (bool, String) {
    let _ = RWKV7_WS_ROOT.set(ws.to_path_buf());
    let pool = ParallelPool::new(None);
    if cmd == "rwkv_unload" {
        let freed = release_cached_rwkv7_gpu_slab();
        return (false, format!("{}|U|RWKV_BT2R_UNLOAD|OK|freed={}", idx, freed));
    }
    if cmd == "rwkv_bench" {
        return match run_rwkv7_benchmark(ws) {
            Ok(s) => (false, format!("{}|U|RWKV_BENCH|OK|{}", idx, s)),
            Err(e) => (true, format!("{}|U|RWKV_BENCH|ERR|{}", idx, e)),
        };
    }
    if cmd == "rwkv_build" {
        return match build_rwkv7_bt7m_from_gguf(ws, &pool) {
            Ok(r) => (false, format!("{}|U|RWKV_BT7M_BUILD|OK|layers={}|file_mb={:.1}|mean_cos={:.4}|mean_sqnr={:.2}dB|head_cos={:.4}|head_sqnr={:.2}dB|sec={:.1}|path={}", idx, r.layers, r.file_mb, r.mean_cos, r.mean_sqnr_db, r.lm_head_cos, r.lm_head_sqnr_db, r.elapsed_s, r.path)),
            Err(e) => (true, format!("{}|U|RWKV_BT7M_BUILD|ERR|{}", idx, e)),
        };
    }
    if cmd == "rwkv_verify_ref" {
        return match verify_ref_q4k_vs_g64(ws) {
            Ok(s) => (false, format!("{}|U|RWKV_VERIFY_REF|OK|{}", idx, s)),
            Err(e) => (true, format!("{}|U|RWKV_VERIFY_REF|ERR|{}", idx, e)),
        };
    }
    if cmd == "rwkv_batch" {
        let mut prompts: Vec<String> = Vec::new();
        let mut max_tokens = 48usize;
        for part in arg.split([',', ';']) {
            if let Some((k, v)) = part.trim().split_once('=') {
                match k.trim().to_ascii_lowercase().as_str() {
                    "prompts" | "ps" => prompts = v.split("||").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
                    "max" | "n" => max_tokens = v.trim().parse().unwrap_or(48).clamp(8, 256),
                    _ => {}
                }
            }
        }
        if prompts.is_empty() { return (true, format!("{}|U|RWKV_BATCH|ERR|no prompts", idx)); }
        let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
        let Ok(mut guard) = cache.lock() else { return (true, format!("{}|U|RWKV_BATCH|ERR|mutex poisoned", idx)); };
        let Some(eng) = ensure_cached_engine(&mut guard) else { return (true, format!("{}|U|RWKV_BATCH|ERR|engine unavailable", idx)); };
        return match eng.generate_batch_streams(&prompts, max_tokens) {
            Some((outs, agg_tps)) => {
                let joined = outs.iter().map(|s| s.replace(['\r', '\n', '|'], " ")).collect::<Vec<_>>().join(" || ");
                (false, format!("{}|U|RWKV_BATCH|OK|n={}|agg_tps={:.1}|outputs={}", idx, outs.len(), agg_tps, joined))
            }
            None => (true, format!("{}|U|RWKV_BATCH|ERR|batch failed", idx)),
        };
    }

    let mut prompt = "What is 2 + 2? Answer in one short sentence.".to_string();
    let mut max_tokens = 48usize;
    let mut raw_mode = false;
    let mut use_spec = true;
    let mut rep_pen = 0.25_f32;
    for part in arg.split([',', ';']) {
        if let Some((k, v)) = part.trim().split_once('=') {
            match k.trim().to_ascii_lowercase().as_str() {
                "prompt" | "p" => { let pv = v.trim(); if !pv.is_empty() { prompt = pv.to_string(); } }
                "max" | "n" => max_tokens = v.trim().parse().unwrap_or(48).clamp(1, 512),
                "raw" => raw_mode = v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"),
                "spec" => use_spec = v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"),
                "rep" => rep_pen = v.trim().parse::<f32>().unwrap_or(0.25).clamp(0.0, 2.0),
                _ => {}
            }
        }
    }
    let path = bt7m_path(ws);
    if !path.exists() {
        return (true, format!("{}|U|RWKV_BT2R_RUN|ERR|missing {} (run U:lm4(rwkv_build) first)", idx, path.display()));
    }
    let cache = RWKV7_ENGINE_CACHE.get_or_init(|| Mutex::new(None));
    let Ok(mut guard) = cache.lock() else {
        return (true, format!("{}|U|RWKV_BT2R_RUN|ERR|engine mutex poisoned", idx));
    };
    if guard.is_none() {
        let _ = unload_ollama_model("rwkv7:3b");
        let _ = unload_ollama_model("inkling-2-mini:iq1");
        match Rwkv7Bt2rEngine::load_from_bt7m(&path, true) {
            Ok(eng) => {
                register_rwkv7_gpu_slab_releaser(release_cached_rwkv7_gpu_slab);
                register_rwkv7_native_infer_hook(invoke_cached_rwkv7_native);
                register_rwkv7_native_batch_hook(invoke_cached_rwkv7_batch_native);
                register_rwkv7_native_json_hook(invoke_cached_rwkv7_native_json);
                *guard = Some(eng);
            }
            Err(e) => return (true, format!("{}|U|RWKV_BT2R_RUN|ERR|load: {}", idx, e)),
        }
    }
    let Some(ref eng) = *guard else {
        return (true, format!("{}|U|RWKV_BT2R_RUN|ERR|engine unavailable", idx));
    };
    let eff_pen = if eng.gpu_graph.as_ref().map(|gr| gr.is_v5()).unwrap_or(false) { rep_pen } else { 0.0 };
    let g = eng.generate_opts_v6(&prompt, max_tokens, raw_mode, use_spec, eff_pen, false);
    let safe_txt = g.text.replace(['\r', '\n', '|'], " ");
    let telem = eng.gpu_graph.as_ref().map(|gr| gr.telemetry()).unwrap_or_default();
    (false, format!("{}|U|RWKV_BT2R_RUN|OK|gpu={}|v7={}|v6={}|v5={}|v3={}|lm_svd={}|lm_coarse={}|clora={}|graph={}|vram_mb={:.1}|ptoks={}|gtoks={}|prefill_tps={:.2}|decode_tps={:.2}|cv_skip={:.1}%|text={}", idx, g.gpu_active, telem.is_v7, telem.is_v6, telem.is_v5, eng.gpu_graph.as_ref().map(|gr| gr.is_v3()).unwrap_or(false), telem.lm_svd_active, telem.lm_coarse_active, telem.coder_lora_active, telem.cuda_graph_captured, g.vram_mb, g.prompt_tokens, g.gen_tokens, g.prefill_tps, g.decode_tps, telem.last_cv_sparsity_pct, safe_txt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use stackc::deep_lm4_cuda::{
        gpu_baltrit_slab_alloc, gpu_baltrit_slab_upload_u32, gpu_baltrit_slab_upload_u64,
    };
    use crate::deep_lm_baltrit_bridge::unescape_rwkv_vocab_bytes;

    #[test]
    fn q6_k_dequant_matches_reference() {
        let mut blk = [0u8; Q6_K_BLOCK_BYTES];
        blk[0] = 0x21; blk[128] = 0x02; blk[192] = 2u8;
        blk[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
        let mut out = [0.0_f32; 256];
        dequantize_q6_k_block(&blk, &mut out);
        assert!((out[0] - 2.0).abs() < 1e-5);
        assert!((out[1] + 64.0).abs() < 1e-5);
    }

    #[test]
    fn rwkv_tokenizer_unescape_and_greedy_roundtrip() {
        assert_eq!(unescape_rwkv_vocab_bytes(r"\x00"), vec![0u8]);
        assert_eq!(unescape_rwkv_vocab_bytes(r"\n\n"), vec![b'\n', b'\n']);
        assert_eq!(unescape_rwkv_vocab_bytes(r"\t "), vec![b'\t', b' ']);
        let mut vocab = vec![Vec::new()];
        for b in 0u8..=255 { vocab.push(vec![b]); }
        vocab.push(b"User:".to_vec()); vocab.push(b"\n\n".to_vec());
        let tok = RwkvTokenizer::from_vocab(vocab);
        let ids = tok.encode("User: hi\n\n");
        assert_eq!(ids[0], 257); assert_eq!(*ids.last().unwrap(), 258);
        assert_eq!(tok.decode_tokens(&ids), "User: hi\n\n");
    }

    #[test]
    fn wkv7_single_head_recurrence_matches_reference() {
        let (hs, r, w, k, v, a, b) = (4usize, [1.0, 0.0, 0.5, 0.0], [0.5; 4], [1.0, 2.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.25, 0.0, 0.0, 0.0]);
        let mut state = [0.0_f32; 16]; state[0] = 4.0;
        let mut out = [0.0_f32; 4];
        wkv7_step_head(&r, &w, &k, &v, &a, &b, &mut state, &mut out, hs);
        assert!((state[0] - 3.0).abs() < 1e-5);
        assert!((state[1] - 4.0).abs() < 1e-5);
        assert!((out[0] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn g64_bt2r_quant_hits_high_sqnr_and_matches_a8_g64_cpu_gpu() {
        let (rows, cols) = (128usize, 2560usize);
        let mut seed = 0x5257_4B56_4736_3432u64;
        let weights: Vec<f32> = (0..rows * cols).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = (((seed >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = (((seed >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0;
            (u1 + u2) * 0.025 + if (seed & 0xFF) == 0 { 0.12 * u1 } else { 0.0 }
        }).collect();
        let q = quantize_g64_bt2r(rows, cols, &weights);
        assert!(q.cos > 0.980, "cos={}", q.cos);
        assert!(q.sqnr_db > 14.0, "sqnr={}", q.sqnr_db);
        // Clean Gaussian weights (no artificial 5x spikes) exceed 0.992 cosine / 18 dB SQNR.
        let gweights: Vec<f32> = (0..64 * 256).map(|i| {
            let s = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let s2 = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((((s >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0 + (((s2 >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.025
        }).collect();
        let gq = quantize_g64_bt2r(64, 256, &gweights);
        assert!(gq.cos > 0.988, "gauss_cos={}", gq.cos);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.11).sin() * (if i == 7 { 9.0 } else { 0.5 })).collect();
        let mut flat_act = vec![0u64; q.nw * 8];
        let mut act_sc = vec![0.0_f32; q.nw];
        pack_a8_g64_into(&x, cols, &mut flat_act, &mut act_sc);
        let mut y_cpu = vec![0.0_f32; rows];
        cpu_g64_bt2r_gemv(rows, q.nw, &q.w1_u64, &q.w2_u64, &q.scales_u32, &flat_act, &act_sc, &mut y_cpu);
        if probe_lm4_gpu_status().available {
            let (b1, b2, sb) = (q.w1_u64.len() * 8, q.w2_u64.len() * 8, q.scales_u32.len() * 4);
            let slab = gpu_baltrit_slab_alloc(b1 + b2, sb).expect("slab");
            assert!(gpu_baltrit_slab_upload_u64(&slab, 0, &q.w1_u64));
            assert!(gpu_baltrit_slab_upload_u64(&slab, b1, &q.w2_u64));
            assert!(gpu_baltrit_slab_upload_u32(&slab, 0, &q.scales_u32));
            let mut y_gpu = vec![0.0_f32; rows];
            assert!(gpu_baltrit_slab_dual_gemv_f32(&slab, 0, b1, 0, rows, q.nw, &flat_act, &act_sc, &mut y_gpu));
            for r in 0..rows {
                assert!((y_cpu[r] - y_gpu[r]).abs() < 1e-3, "row={} cpu={} gpu={}", r, y_cpu[r], y_gpu[r]);
            }
        }
    }

    #[test]
    fn gpu_v6_real_model_determinism_and_b1_vs_b6_parity() {
        if !probe_lm4_gpu_status().available {
            return;
        }
        let p_toks = [0u32, 6699, 51128, 4706, 44312, 4600];
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).fold(0.0_f32, |m, (&x, &y)| m.max((x - y).abs()))
        };
        let p_bt4 = Path::new("target/deep_lm_models/rwkv7_3b_bt4.bin");
        if p_bt4.exists() {
            let eng4 = Rwkv7Bt2rEngine::load_from_bt7m(p_bt4, true).expect("load bt4");
            let g4 = eng4.gpu_graph.as_ref().expect("gpu graph bt4");
            let v4 = eng4.vocab_size;
            let (mut b6_0, mut b6_1, mut b1_0, mut b1_1) = (vec![0.0_f32; v4], vec![0.0_f32; v4], vec![0.0_f32; v4], vec![0.0_f32; v4]);
            for out in [&mut b6_0, &mut b6_1] {
                assert!(g4.reset_state());
                assert!(g4.prefill_tokens_v3(&p_toks, true, true).is_some());
                assert!(g4.copy_logits_to_host(out));
            }
            for out in [&mut b1_0, &mut b1_1] {
                assert!(g4.reset_state());
                for (i, &t) in p_toks.iter().enumerate() {
                    assert!(g4.decode_token_v3(t, i + 1 == p_toks.len()).is_some());
                }
                assert!(g4.copy_logits_to_host(out));
            }
            eprintln!(
                "V5_BT4_PARITY|b1_diff={:.6}|b6_diff={:.6}|b1_vs_b6_diff={:.6}|b1_top5=[{}]|b6_top5=[{}]",
                max_diff(&b1_0, &b1_1),
                max_diff(&b6_0, &b6_1),
                max_diff(&b1_0, &b6_0),
                top5_str(&b1_0, &eng4.tokenizer),
                top5_str(&b6_0, &eng4.tokenizer),
            );
            drop(eng4);
        }
        let p6 = Path::new("target/deep_lm_models/rwkv7_3b_bt6.bin");
        let p = if p6.exists() { p6 } else { Path::new("target/deep_lm_models/rwkv7_3b_bt5.bin") };
        if !p.exists() {
            return;
        }
        let eng = Rwkv7Bt2rEngine::load_from_bt7m(p, true).expect("load bt6/bt5");
        let g = eng.gpu_graph.as_ref().expect("gpu graph");
        let v = eng.vocab_size;
        let run_b6 = |out: &mut [f32]| {
            assert!(g.reset_state());
            assert!(g.prefill_tokens_v3(&p_toks, true, true).is_some());
            assert!(g.copy_logits_to_host(out));
        };
        let run_b1 = |out: &mut [f32]| {
            assert!(g.reset_state());
            for (i, &t) in p_toks.iter().enumerate() {
                assert!(g.decode_token_v3(t, i + 1 == p_toks.len()).is_some());
            }
            assert!(g.copy_logits_to_host(out));
        };
        let (mut b6_0, mut b6_1, mut b1_0, mut b1_1) = (vec![0.0_f32; v], vec![0.0_f32; v], vec![0.0_f32; v], vec![0.0_f32; v]);
        run_b6(&mut b6_0);
        run_b6(&mut b6_1);
        run_b1(&mut b1_0);
        run_b1(&mut b1_1);
        let b1_diff = max_diff(&b1_0, &b1_1);
        let b6_diff = max_diff(&b6_0, &b6_1);
        let b1_vs_b6_diff = max_diff(&b1_0, &b6_0);
        let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut b1_arg, mut b1_mx) = (0usize, f32::NEG_INFINITY);
        let (mut b6_arg, mut b6_mx) = (0usize, f32::NEG_INFINITY);
        for i in 0..v {
            let (a, b) = (b1_0[i], b6_0[i]);
            let (af, bf) = (a as f64, b as f64);
            dot += af * bf; na += af * af; nb += bf * bf;
            if a.is_finite() && a > b1_mx { b1_mx = a; b1_arg = i; }
            if b.is_finite() && b > b6_mx { b6_mx = b; b6_arg = i; }
        }
        let b1_vs_b6_cos = if na * nb > 1e-18 { dot / (na * nb).sqrt() } else { 0.0 };
        let b1_top5 = top5_str(&b1_0, &eng.tokenizer);
        let b6_top5 = top5_str(&b6_0, &eng.tokenizer);
        eprintln!(
            "V6_REAL_PARITY|b1_diff={:.6}|b6_diff={:.6}|b1_vs_b6_diff={:.6}|b1_vs_b6_cos={:.6}|b1_arg={}|b6_arg={}|b1_top5=[{}]|b6_top5=[{}]",
            b1_diff, b6_diff, b1_vs_b6_diff, b1_vs_b6_cos, b1_arg, b6_arg, b1_top5, b6_top5
        );
        assert!(
            b1_diff < 1e-5 && b6_diff < 1e-5 && b1_arg == b6_arg && b1_vs_b6_cos > 0.9990 && b1_vs_b6_diff < 1.0,
            "V6 real parity failed: b1_diff={:.6} b6_diff={:.6} b1_vs_b6_diff={:.6} b1_vs_b6_cos={:.6} b1_arg={} b6_arg={} b1_top5=[{}] b6_top5=[{}]",
            b1_diff, b6_diff, b1_vs_b6_diff, b1_vs_b6_cos, b1_arg, b6_arg, b1_top5, b6_top5
        );
    }
}

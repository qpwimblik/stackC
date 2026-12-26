//! RWKV-7 `BT7M0002..BT7M0007` Codec, Byte-Trie Tokenizer, `G64-BT2R` Quantizer & GGUF Builder.
//! Extracted from `deep_rwkv7_bt2r_runner.rs` (`cycles = 0`, `loc < 2200`).

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
use stackc::deep_io::now_secs;
use stackc::ecstatica_core::ParallelPool;

use crate::deep_lm_baltrit_bridge::{
    discover_ollama_rwkv7_gguf, f16_to_f32, parse_gguf_tokenizer_tokens,
    read_gguf_tensor_f32_flat, read_gguf_tensor_raw_bytes, GgufFileMeta, GgufTensorInfo,
};
use crate::deep_rwkv7_cuda_graph::BT7M_V6_MAGIC;
pub use crate::deep_rwkv7_quant::{
    cpu_g64_bt2r_gemv_parallel, quantize_cv_colmajor_g64_i4, quantize_g64_i3_parallel,
    quantize_g64_i4_parallel, quantize_lora_g32_i4, quantize_lora_q8_32,
    quantize_wht64_g64_i3_parallel, quantize_wht64_g64_i4_parallel, G64I3Mat, G64I4Mat,
};
const BT7M_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt2r.bin";
const BT7M_V3_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt3.bin";
const BT7M_V4_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt4.bin";
const BT7M_V5_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt5.bin";
const BT7M_V6_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt6.bin";
const BT7M_V7_REL_PATH: &str = "target/deep_lm_models/rwkv7_3b_bt7.bin";
pub(crate) const LN_EPS: f32 = 1e-5;
pub(crate) const GN_EPS: f32 = 64e-5;
pub(crate) const W_DECAY_SCALE: f32 = -0.606_531;
pub(crate) const L2_EPS: f32 = 1e-12;

pub(crate) fn align_up_usize(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

pub(crate) use stackc::deep_io::f32_to_f16_bits as f32_to_f16;

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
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
pub(crate) fn cpu_g64_bt2r_gemv(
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

pub(crate) fn rd_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("eof u32: {}", e))?;
    Ok(u32::from_le_bytes(b))
}
pub(crate) fn rd_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("eof u64: {}", e))?;
    Ok(u64::from_le_bytes(b))
}
pub(crate) fn rd_f32_vec<R: Read>(r: &mut R) -> Result<Vec<f32>, String> {
    let len = rd_u32(r)? as usize;
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw).map_err(|e| format!("eof f32 vec: {}", e))?;
    let mut out = Vec::with_capacity(len);
    for ch in raw.chunks_exact(4) { out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])); }
    Ok(out)
}

#[derive(Clone, Debug)]
pub(crate) struct LoraF32 {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<f32>,
}

impl LoraF32 {
    #[inline]
    pub(crate) fn matvec(&self, x: &[f32], out: &mut [f32]) {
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
pub(crate) struct G64MatHandle {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) nw: usize,
    pub(crate) w1_off: usize,
    pub(crate) w2_off: usize,
    pub(crate) sc_off: usize,
    pub(crate) cpu_w1: Vec<u64>,
    pub(crate) cpu_w2: Vec<u64>,
    pub(crate) cpu_sc: Vec<u32>,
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

pub(crate) fn find_tensor<'a>(meta: &'a GgufFileMeta, name: &str) -> Result<&'a GgufTensorInfo, String> {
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


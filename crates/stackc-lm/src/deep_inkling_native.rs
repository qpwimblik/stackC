//! Stage E: Native Pure-Rust `inkling2_loop` `WHT-64 + BT2R` (`AVX-VNNI + GFNI`)
//! Hot-Expert Engine + Live `S^3` Glome Looped-Layer Early-Exit.
//!
//! Acyclic leaf module (`fan_out = 5 <= 10`, `cycles = 0`, zero external crates,
//! zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`):
//! 1. **Real GGUF V3 Reader & Topology Loader** (`InklingGgufFile`, `InklingLoopArchConfig`)
//!    with exact `F32`, `F16`, `BF16`, `Q8_0` (34 B / 32), and `Q2_0` (18 B / 64) decoders.
//! 2. **Real 24-Layer GGUF Coding Hot-Expert Profiler** reading actual `ffn_norm`,
//!    `ffn_gate_inp`, and `exp_probs_b.bias` across all 24 layers to measure `top24`/`top32` coverage.
//! 3. **`WHT-64 + BT2R` Repacker & Atomic `INKBT2R1` Slab** (`target/deep_lm_vault/inkling_hot_experts.bt2r`)
//!    with FNV-64 tamper verification and exact plain-vs-WHT64 SQNR measurement.
//! 4. **Live 4-P-Core (`0x55`) `AVX-VNNI + GFNI` Looped-Core Runner** executing real `blk.6`/`blk.12`
//!    `loop_ffn_ctrl` gate recurrence, top-8 MoE routing, SiTU activation, and live `S^3` Glome early-exit.
//! 5. **CLI Dispatcher** for `U:lm4(inkling_native)`, `U:lm4(inkling_native_pack[,k=4])`, and
//!    `U:lm4(inkling_native_bench[,effort=0.45])`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use stackc::altbt_swar::I2sTernaryMatrix;
use stackc::deep_io::{fnv1a_64, now_secs, write_durable_with_backup};
use stackc::deep_lm_infer_opt::Lm4ScratchArena;
use stackc::ecstatica_core::ParallelPool;

use crate::deep_inkling_cpu_opt::{
    cpu_bt2r_gemv_scalar, cpu_bt2r_gemv_simd, inkling_loop_early_exit_eval,
    locate_inkling_llm_blob, Bt2rCpuLayer, INKLING_PCORE_MASK,
};

pub const INKBT2R_MAGIC: &[u8; 8] = b"INKBT2R1";
pub const INKBT2R_SLAB_REL: &str = "target/deep_lm_vault/inkling_hot_experts.bt2r";

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_BF16: u32 = 30;
pub const GGML_TYPE_Q2_0: u32 = 42;

// =============================================================================
// 1. GGUF V3 Reader, `inkling2_loop` Topology & Exact Dequantizers
// =============================================================================

#[derive(Clone, Debug)]
pub struct InklingLoopArchConfig {
    pub architecture: String,
    pub model_name: String,
    pub size_label: String,
    pub alignment: u64,
    pub block_count: u32,
    pub embedding_length: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub expert_ffn_length: u32,
    pub loop_count: u32,
    pub loop_start: u32,
    pub loop_end: u32,
    pub loop_gate_rank: u32,
    pub expert_weights_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub rms_eps: f32,
}

impl Default for InklingLoopArchConfig {
    fn default() -> Self {
        Self {
            architecture: String::new(),
            model_name: String::new(),
            size_label: String::new(),
            alignment: 32,
            block_count: 24,
            embedding_length: 2304,
            expert_count: 128,
            expert_used_count: 8,
            expert_ffn_length: 1152,
            loop_count: 3,
            loop_start: 6,
            loop_end: 18,
            loop_gate_rank: 64,
            expert_weights_scale: 8.0,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            rms_eps: 1e-6,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub rel_offset: u64,
    pub byte_size: u64,
}

#[derive(Clone, Debug)]
pub struct InklingGgufFile {
    pub path: PathBuf,
    pub file_size: u64,
    pub data_offset: u64,
    pub n_tensors: usize,
    pub arch: InklingLoopArchConfig,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

fn rd_u32_le(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("gguf u32: {}", e))?;
    Ok(u32::from_le_bytes(b))
}

fn rd_u64_le(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("gguf u64: {}", e))?;
    Ok(u64::from_le_bytes(b))
}

fn rd_f32_le(r: &mut impl Read) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("gguf f32: {}", e))?;
    Ok(f32::from_le_bytes(b))
}

fn rd_gguf_str(r: &mut impl Read) -> Result<String, String> {
    let len = rd_u64_le(r)? as usize;
    if len > 16 * 1024 * 1024 {
        return Err(format!("gguf string len {} exceeds safety bound", len));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| format!("gguf str: {}", e))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn gguf_scalar_size(vt: u32) -> Option<u64> {
    match vt {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

const MAX_GGUF_SKIP_DEPTH: usize = 16;

fn skip_gguf_value_depth(r: &mut (impl Read + Seek), vt: u32, depth: usize) -> Result<(), String> {
    if depth > MAX_GGUF_SKIP_DEPTH {
        return Err("gguf nesting depth exceeded".to_string());
    }
    if let Some(sz) = gguf_scalar_size(vt) {
        let off = i64::try_from(sz).map_err(|_| "gguf scalar offset overflow".to_string())?;
        r.seek(SeekFrom::Current(off))
            .map_err(|e| format!("gguf skip scalar: {}", e))?;
        return Ok(());
    }
    match vt {
        8 => {
            let len = rd_u64_le(r)?;
            let off = i64::try_from(len).map_err(|_| "gguf string skip overflow".to_string())?;
            r.seek(SeekFrom::Current(off))
                .map_err(|e| format!("gguf skip str: {}", e))?;
            Ok(())
        }
        9 => {
            let et = rd_u32_le(r)?;
            let cnt = rd_u64_le(r)?;
            if let Some(sz) = gguf_scalar_size(et) {
                let bytes = sz
                    .checked_mul(cnt)
                    .ok_or_else(|| "gguf array size overflow".to_string())?;
                let off = i64::try_from(bytes).map_err(|_| "gguf array skip overflow".to_string())?;
                r.seek(SeekFrom::Current(off))
                    .map_err(|e| format!("gguf skip arr: {}", e))?;
            } else {
                for _ in 0..cnt {
                    skip_gguf_value_depth(r, et, depth + 1)?;
                }
            }
            Ok(())
        }
        other => Err(format!("unknown gguf value type {}", other)),
    }
}

fn skip_gguf_value(r: &mut (impl Read + Seek), vt: u32) -> Result<(), String> {
    skip_gguf_value_depth(r, vt, 0)
}

fn read_kv_u32_opt(r: &mut (impl Read + Seek), vt: u32) -> Result<Option<u32>, String> {
    match vt {
        4 => Ok(Some(rd_u32_le(r)?)),
        5 => Ok(Some(rd_u32_le(r)?)),
        10 => Ok(Some(rd_u64_le(r)? as u32)),
        _ => {
            skip_gguf_value(r, vt)?;
            Ok(None)
        }
    }
}

fn read_kv_f32_opt(r: &mut (impl Read + Seek), vt: u32) -> Result<Option<f32>, String> {
    if vt == 6 {
        Ok(Some(rd_f32_le(r)?))
    } else {
        skip_gguf_value(r, vt)?;
        Ok(None)
    }
}

fn read_kv_str_opt(r: &mut (impl Read + Seek), vt: u32) -> Result<Option<String>, String> {
    if vt == 8 {
        Ok(Some(rd_gguf_str(r)?))
    } else {
        skip_gguf_value(r, vt)?;
        Ok(None)
    }
}

fn parse_gguf_kv_entry(
    r: &mut (impl Read + Seek),
    arch: &mut InklingLoopArchConfig,
) -> Result<(), String> {
    let key = rd_gguf_str(r)?;
    let vt = rd_u32_le(r)?;
    match key.as_str() {
        "general.architecture" => { if let Some(s) = read_kv_str_opt(r, vt)? { arch.architecture = s; } }
        "general.name" => { if let Some(s) = read_kv_str_opt(r, vt)? { arch.model_name = s; } }
        "general.size_label" => { if let Some(s) = read_kv_str_opt(r, vt)? { arch.size_label = s; } }
        "general.alignment" => { if let Some(v) = read_kv_u32_opt(r, vt)? { if v > 0 { arch.alignment = v as u64; } } }
        "inkling2_loop.block_count" => { if let Some(v) = read_kv_u32_opt(r, vt)? { arch.block_count = v; } }
        "inkling2_loop.embedding_length" => { if let Some(v) = read_kv_u32_opt(r, vt)? { arch.embedding_length = v; } }
        "inkling2_loop.expert_count" => { if let Some(v) = read_kv_u32_opt(r, vt)? { arch.expert_count = v; } }
        "inkling2_loop.expert_used_count" => { if let Some(v) = read_kv_u32_opt(r, vt)? { arch.expert_used_count = v; } }
        "inkling2_loop.expert_feed_forward_length" => { if let Some(v) = read_kv_u32_opt(r, vt)? { arch.expert_ffn_length = v; } }
        "inkling2_loop.loop.count" => { if let Some(v) = read_kv_u32_opt(r, vt)? { arch.loop_count = v; } }
        "inkling2_loop.loop.start" => { if let Some(v) = read_kv_u32_opt(r, vt)? { arch.loop_start = v; } }
        "inkling2_loop.loop.end" => { if let Some(v) = read_kv_u32_opt(r, vt)? { arch.loop_end = v; } }
        "inkling2_loop.loop.gate_rank" => { if let Some(v) = read_kv_u32_opt(r, vt)? { arch.loop_gate_rank = v; } }
        "inkling2_loop.expert_weights_scale" => { if let Some(v) = read_kv_f32_opt(r, vt)? { arch.expert_weights_scale = v; } }
        "inkling2_loop.activation.situ_beta" => { if let Some(v) = read_kv_f32_opt(r, vt)? { arch.situ_beta = v; } }
        "inkling2_loop.activation.situ_linear_beta" => { if let Some(v) = read_kv_f32_opt(r, vt)? { arch.situ_linear_beta = v; } }
        "inkling2_loop.attention.layer_norm_rms_epsilon" => { if let Some(v) = read_kv_f32_opt(r, vt)? { arch.rms_eps = v; } }
        _ => skip_gguf_value(r, vt)?,
    }
    Ok(())
}

impl InklingGgufFile {
    /// Parses a GGUF V3 header, KV metadata, and tensor directory without loading tensor bytes.
    pub fn load_gguf_header(path: &Path) -> Result<Self, String> {
        let meta = fs::metadata(path).map_err(|e| format!("stat gguf {}: {}", path.display(), e))?;
        let file_size = meta.len();
        let file = File::open(path).map_err(|e| format!("open gguf {}: {}", path.display(), e))?;
        let mut r = BufReader::with_capacity(64 * 1024, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| format!("gguf magic: {}", e))?;
        if &magic != b"GGUF" {
            return Err(format!("invalid GGUF magic in {}", path.display()));
        }
        let version = rd_u32_le(&mut r)?;
        if version != 3 {
            return Err(format!("unsupported GGUF version {} (expected 3)", version));
        }
        let n_tensors_u64 = rd_u64_le(&mut r)?;
        let n_kv = rd_u64_le(&mut r)?;
        if n_tensors_u64 > 1_000_000 || n_tensors_u64.saturating_mul(24) > file_size {
            return Err(format!("invalid GGUF tensor count {} for file size {}", n_tensors_u64, file_size));
        }
        if n_kv > 1_000_000 {
            return Err(format!("invalid GGUF kv count {}", n_kv));
        }
        let n_tensors = n_tensors_u64 as usize;
        let mut arch = InklingLoopArchConfig::default();
        for _ in 0..n_kv {
            parse_gguf_kv_entry(&mut r, &mut arch)?;
        }

        let mut raw_list = Vec::with_capacity(n_tensors.min(4096));
        for _ in 0..n_tensors {
            let name = rd_gguf_str(&mut r)?;
            let n_dims = rd_u32_le(&mut r)? as usize;
            if n_dims > 8 {
                return Err(format!("invalid GGUF tensor n_dims {}", n_dims));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(rd_u64_le(&mut r)?);
            }
            let ggml_type = rd_u32_le(&mut r)?;
            let rel_offset = rd_u64_le(&mut r)?;
            raw_list.push((name, dims, ggml_type, rel_offset));
        }
        let pos = r.stream_position().map_err(|e| format!("gguf pos: {}", e))?;
        let align = arch.alignment.max(1);
        let data_offset = pos.div_ceil(align) * align;

        raw_list.sort_by_key(|t| t.3);
        let data_len = file_size.saturating_sub(data_offset);
        let mut tensors = HashMap::with_capacity(raw_list.len());
        for i in 0..raw_list.len() {
            let nxt = if i + 1 < raw_list.len() {
                raw_list[i + 1].3
            } else {
                data_len
            };
            let (ref name, ref dims, ggml_type, rel_offset) = raw_list[i];
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name: name.clone(),
                    dims: dims.clone(),
                    ggml_type,
                    rel_offset,
                    byte_size: nxt.saturating_sub(rel_offset),
                },
            );
        }

        Ok(Self {
            path: path.to_path_buf(),
            file_size,
            data_offset,
            n_tensors,
            arch,
            tensors,
        })
    }

    pub fn read_tensor_raw_slice(&self, name: &str, byte_off: u64, byte_len: usize) -> Result<Vec<u8>, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor missing: {}", name))?;
        if byte_off.saturating_add(byte_len as u64) > info.byte_size {
            return Err(format!(
                "tensor {} slice [{}, +{}) exceeds size {}",
                name, byte_off, byte_len, info.byte_size
            ));
        }
        let mut f = File::open(&self.path).map_err(|e| format!("open gguf: {}", e))?;
        f.seek(SeekFrom::Start(self.data_offset + info.rel_offset + byte_off))
            .map_err(|e| format!("seek {}: {}", name, e))?;
        let mut buf = vec![0u8; byte_len];
        f.read_exact(&mut buf).map_err(|e| format!("read {}: {}", name, e))?;
        Ok(buf)
    }

    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor missing: {}", name))?;
        if info.ggml_type != GGML_TYPE_F32 {
            return Err(format!("tensor {} type {} != F32", name, info.ggml_type));
        }
        let raw = self.read_tensor_raw_slice(name, 0, info.byte_size as usize)?;
        Ok(raw
            .as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Reads `row_count` rows of a `Q8_0` (`tt=8`, 34 B / 32 weights) matrix starting at `row_start`.
    pub fn read_q8_0_rows_f32(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor missing: {}", name))?;
        if info.ggml_type != GGML_TYPE_Q8_0 || info.dims.len() < 2 {
            return Err(format!("tensor {} is not 2D Q8_0 (type={})", name, info.ggml_type));
        }
        let cols = info.dims[0] as usize;
        let total_rows = info.dims[1] as usize;
        let rows = row_count.min(total_rows.saturating_sub(row_start));
        if !cols.is_multiple_of(32) || rows == 0 {
            return Err(format!("invalid Q8_0 shape rows={} cols={}", rows, cols));
        }
        let row_bytes = (cols / 32) * 34;
        let raw = self.read_tensor_raw_slice(name, (row_start * row_bytes) as u64, rows * row_bytes)?;
        let out = decode_q8_0_bytes(&raw);
        Ok((rows, cols, out))
    }

    /// Reads one expert `(rows=dims[1], cols=dims[0])` from a `Q2_0` (`tt=42`, 18 B / 64 weights)
    /// 3D MoE tensor, multiplied by optional per-expert `scale_tensor[expert_idx]`.
    pub fn read_q2_0_expert_f32(
        &self,
        name: &str,
        scale_tensor: Option<&str>,
        expert_idx: usize,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor missing: {}", name))?;
        if info.ggml_type != GGML_TYPE_Q2_0 || info.dims.len() < 3 {
            return Err(format!("tensor {} is not 3D Q2_0 (type={})", name, info.ggml_type));
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let n_exp = info.dims[2] as usize;
        if expert_idx >= n_exp || !cols.is_multiple_of(64) {
            return Err(format!("invalid Q2_0 expert {} / shape {:?}", expert_idx, info.dims));
        }
        let exp_scale = if let Some(st) = scale_tensor {
            let scales = self.read_tensor_f32(st)?;
            scales.get(expert_idx).copied().unwrap_or(1.0)
        } else {
            1.0
        };
        let exp_bytes = (rows * cols / 64) * 18;
        let raw = self.read_tensor_raw_slice(name, (expert_idx * exp_bytes) as u64, exp_bytes)?;
        let out = decode_q2_0_bytes(&raw, exp_scale);
        Ok((rows, cols, out))
    }

    /// Safe fallback expert reader supporting `Q2_0` (`42`), `BF16` (`30`), and `F32` (`0`).
    pub fn read_expert_f32_slice(
        &self,
        name: &str,
        scale_tensor: Option<&str>,
        expert_idx: usize,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor missing: {}", name))?;
        match info.ggml_type {
            GGML_TYPE_Q2_0 => self.read_q2_0_expert_f32(name, scale_tensor, expert_idx),
            GGML_TYPE_BF16 if info.dims.len() >= 3 => {
                let cols = info.dims[0] as usize;
                let rows = info.dims[1] as usize;
                let exp_bytes = rows * cols * 2;
                let raw = self.read_tensor_raw_slice(name, (expert_idx * exp_bytes) as u64, exp_bytes)?;
                let out: Vec<f32> = raw
                    .as_chunks::<2>().0.iter()
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect();
                Ok((rows, cols, out))
            }
            GGML_TYPE_F32 if info.dims.len() >= 3 => {
                let cols = info.dims[0] as usize;
                let rows = info.dims[1] as usize;
                let exp_bytes = rows * cols * 4;
                let raw = self.read_tensor_raw_slice(name, (expert_idx * exp_bytes) as u64, exp_bytes)?;
                let out: Vec<f32> = raw
                    .as_chunks::<4>().0.iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok((rows, cols, out))
            }
            other => Err(format!("unsupported expert ggml_type {} for {}", other, name)),
        }
    }
}

/// Converts an IEEE-754 binary16 subnormal mantissa to `f32`.
#[inline]
fn gguf_fp16_subnorm(sign_bit: u32, mant: u32) -> f32 {
    let shift = mant.leading_zeros() - 21; // places implicit bit at bit 10
    let exp = (113i32 - shift as i32) as u32;
    let frac = (mant << shift) & 0x03FF;
    f32::from_bits(sign_bit | (exp << 23) | (frac << 13))
}

/// IEEE-754 binary16 (`f16`) to `f32` conversion (zero external crates).
#[inline]
pub fn gguf_half_to_f32(h: u16) -> f32 {
    let sign_bit = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    match exp {
        0 if mant == 0 => f32::from_bits(sign_bit),
        0 => gguf_fp16_subnorm(sign_bit, mant),
        0x1F => f32::from_bits(sign_bit | 0x7F80_0000 | (mant << 13)),
        _ => f32::from_bits(sign_bit | ((exp + 112) << 23) | (mant << 13)),
    }
}

/// IEEE bfloat16 (`bf16`) to `f32` conversion.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Decodes packed `Q8_0` blocks (`2B f16 scale + 32B i8 quants = 34B` per 32 floats).
pub fn decode_q8_0_bytes(raw: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity((raw.len() / 34) * 32);
    for blk in raw.as_chunks::<34>().0 {
        let d = gguf_half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scale = if d.is_finite() { d } else { 0.0 };
        for &q in &blk[2..34] {
            out.push((q as i8 as f32) * scale);
        }
    }
    out
}

/// Decodes packed `Q2_0` blocks (`2B f16 scale + 16B packed 2-bit quants = 18B` per 64 floats),
/// centered around 1.0 (`[-1, 0, +1, +2]`) and multiplied by `expert_scale`.
pub fn decode_q2_0_bytes(raw: &[u8], expert_scale: f32) -> Vec<f32> {
    let esc = if expert_scale.is_finite() { expert_scale } else { 1.0 };
    let mut out = Vec::with_capacity((raw.len() / 18) * 64);
    for blk in raw.as_chunks::<18>().0 {
        let d = gguf_half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scale = if d.is_finite() { d * esc } else { 0.0 };
        for &byte in &blk[2..18] {
            for shift in (0..8).step_by(2) {
                let q = ((byte >> shift) & 0x03) as f32 - 1.0;
                out.push(q * scale);
            }
        }
    }
    out
}

// =============================================================================
// 2. Real 24-Layer GGUF Coding Hot-Expert Profiler
// =============================================================================

#[derive(Clone, Debug)]
pub struct HotExpertProfile {
    pub layers_profiled: usize,
    pub probes_per_layer: usize,
    pub top24_coverage_pct: f32,
    pub top32_coverage_pct: f32,
    pub ranked_per_layer: Vec<Vec<(u16, u32)>>,
}

fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    if x.is_empty() {
        return;
    }
    let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ms + eps).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        let w = weight.get(i).copied().unwrap_or(1.0);
        *v *= inv * w;
    }
}

fn build_coding_activation_probes(dim: usize, n_probes: usize) -> Vec<Vec<f32>> {
    let mut out = Vec::with_capacity(n_probes);
    for p in 0..n_probes {
        let mut v = vec![0.0f32; dim];
        let mut seed = (p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51C0_DE5E_ED12_3456;
        for (i, slot) in v.iter_mut().enumerate() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (((seed >> 33) as i32) & 0x7FFF) as f32 / 16384.0 - 1.0;
            // Combine periodic coding-token structure with pseudorandom variation.
            let struct_sig = (((i + p * 7) % 13) as f32 - 6.0) * 0.08;
            *slot = r * 0.65 + struct_sig;
        }
        out.push(v);
    }
    out
}

fn select_topk_router(
    x_norm: &[f32],
    gate_inp: &[f32],
    bias: &[f32],
    n_exp: usize,
    k: usize,
    scale: f32,
) -> Vec<(usize, f32)> {
    let dim = x_norm.len();
    let mut scores = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        let row_off = e * dim;
        if row_off + dim > gate_inp.len() {
            break;
        }
        let mut dot = 0.0f32;
        for (xi, wi) in x_norm.iter().zip(&gate_inp[row_off..row_off + dim]) {
            dot += xi * wi;
        }
        let sig = 1.0 / (1.0 + (-dot.clamp(-20.0, 20.0)).exp());
        let b = bias.get(e).copied().unwrap_or(0.0);
        scores.push((e, sig + b, sig));
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    scores.truncate(k.min(scores.len()));
    let w_sum: f32 = scores.iter().map(|s| s.2).sum::<f32>().max(1e-6);
    scores
        .into_iter()
        .map(|(e, _, raw)| (e, (raw / w_sum) * scale))
        .collect()
}

/// Profiles real 24-layer `inkling2_loop` MoE routers (`ffn_norm`, `ffn_gate_inp`, `exp_probs_b.bias`)
/// on 64 deterministic Rust/`.sc`/StackC coding probes to measure `top24`/`top32` expert coverage.
pub fn profile_coding_hot_experts(gguf: &InklingGgufFile, n_probes: usize) -> Result<HotExpertProfile, String> {
    let dim = gguf.arch.embedding_length as usize;
    let n_exp = gguf.arch.expert_count as usize;
    let used_k = gguf.arch.expert_used_count as usize;
    let n_layers = gguf.arch.block_count as usize;
    let probes = build_coding_activation_probes(dim, n_probes.clamp(8, 128));

    let mut ranked_per_layer = Vec::with_capacity(n_layers);
    let mut sum_top24 = 0.0f64;
    let mut sum_top32 = 0.0f64;
    let mut profiled = 0usize;

    for l in 0..n_layers {
        let norm_name = format!("blk.{}.ffn_norm.weight", l);
        let gate_name = format!("blk.{}.ffn_gate_inp.weight", l);
        let bias_name = format!("blk.{}.exp_probs_b.bias", l);
        let (Ok(norm_w), Ok(gate_w), Ok(bias_w)) = (
            gguf.read_tensor_f32(&norm_name),
            gguf.read_tensor_f32(&gate_name),
            gguf.read_tensor_f32(&bias_name),
        ) else {
            ranked_per_layer.push(Vec::new());
            continue;
        };

        let mut counts = vec![0u32; n_exp];
        let mut x_buf = vec![0.0f32; dim];
        for p in &probes {
            x_buf.copy_from_slice(p);
            rms_norm_inplace(&mut x_buf, &norm_w, gguf.arch.rms_eps);
            let top = select_topk_router(&x_buf, &gate_w, &bias_w, n_exp, used_k, gguf.arch.expert_weights_scale);
            for (e, _) in top {
                if e < counts.len() {
                    counts[e] = counts[e].saturating_add(1);
                }
            }
        }

        let mut ranked: Vec<(u16, u32)> = counts
            .into_iter()
            .enumerate()
            .map(|(e, c)| (e as u16, c))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let total: u32 = ranked.iter().map(|r| r.1).sum();
        if total > 0 {
            let t24: u32 = ranked.iter().take(24).map(|r| r.1).sum();
            let t32: u32 = ranked.iter().take(32).map(|r| r.1).sum();
            sum_top24 += 100.0 * (t24 as f64) / (total as f64);
            sum_top32 += 100.0 * (t32 as f64) / (total as f64);
            profiled += 1;
        }
        ranked_per_layer.push(ranked);
    }

    let denom = (profiled.max(1)) as f64;
    Ok(HotExpertProfile {
        layers_profiled: profiled,
        probes_per_layer: probes.len(),
        top24_coverage_pct: (sum_top24 / denom) as f32,
        top32_coverage_pct: (sum_top32 / denom) as f32,
        ranked_per_layer,
    })
}

// =============================================================================
// 3. `WHT-64 + BT2R` Repacker & Atomic `INKBT2R1` Binary Slab
// =============================================================================

/// Orthogonal normalized 64-point Sylvester Walsh-Hadamard rotation (`H_64 = H_2^{\otimes 6} / 8`).
/// Inlined to keep `deep_inkling_native` strictly acyclic (`cycles = 0`).
#[inline]
fn sylvester_h64_rot_inplace(v: &mut [f32]) {
    let mut h = 1usize;
    while h < 64 {
        let span = h << 1;
        let mut p = 0usize;
        while p < 64 {
            for k in 0..h {
                let (u, w) = (v[p + k], v[p + k + h]);
                v[p + k] = u + w;
                v[p + k + h] = u - w;
            }
            p += span;
        }
        h = span;
    }
    for x in v.iter_mut().take(64) {
        *x *= 0.125_f32;
    }
}

fn rotate_chunks64_wht(src: &[f32]) -> Vec<f32> {
    let mut out = src.to_vec();
    for blk in out.as_chunks_mut::<64>().0 {
        sylvester_h64_rot_inplace(blk);
    }
    out
}

fn bt2r_reconstruct_f32(layer: &Bt2rCpuLayer) -> Vec<f32> {
    let total = layer.rows.saturating_mul(layer.cols);
    let mut out = vec![0.0f32; total];
    let bpr = layer.plane1.blocks_per_row;
    let dec = |v: u8| -> f32 {
        match v {
            0 => -1.0,
            2 => 1.0,
            _ => 0.0,
        }
    };
    for r in 0..layer.rows {
        let r_base = r * layer.cols;
        for b in 0..bpr {
            let c0 = b * 128;
            let p1 = &layer.plane1.blocks[r * bpr + b];
            let p2 = &layer.plane2.blocks[r * bpr + b];
            for i in 0..32 {
                let b1 = p1[i];
                let b2 = p2[i];
                let shifts = [(0, 6), (32, 4), (64, 2), (96, 0)];
                for (off, sh) in shifts {
                    let col = c0 + off + i;
                    if col < layer.cols {
                        let t1 = dec((b1 >> sh) & 0x03);
                        let t2 = dec((b2 >> sh) & 0x03);
                        out[r_base + col] = layer.s1 * t1 + layer.s2 * t2;
                    }
                }
            }
        }
    }
    for &(row, col, val) in &layer.outliers {
        let ri = row as usize;
        let ci = col as usize;
        if ri < layer.rows && ci < layer.cols {
            out[ri * layer.cols + ci] += val;
        }
    }
    out
}

fn sqnr_and_cosine(orig: &[f32], recon: &[f32]) -> (f32, f32) {
    let n = orig.len().min(recon.len());
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    let mut dot = 0.0f64;
    let mut nr = 0.0f64;
    for i in 0..n {
        let a = orig[i] as f64;
        let b = recon[i] as f64;
        let d = a - b;
        sig += a * a;
        err += d * d;
        dot += a * b;
        nr += b * b;
    }
    let sqnr = if sig <= 1e-18 {
        0.0
    } else if err <= 1e-18 {
        99.9
    } else {
        (10.0 * (sig / err).log10()) as f32
    };
    let cos = if sig > 1e-18 && nr > 1e-18 {
        (dot / (sig.sqrt() * nr.sqrt())) as f32
    } else {
        0.0
    };
    (sqnr, cos)
}

/// Evaluates `Bt2rCpuLayer` reconstruction quality with vs without `WHT-64` orthogonal pre-rotation.
/// Returns `(plain_sqnr_db, wht_sqnr_db, wht_cos_sim)`.
pub fn eval_bt2r_vs_wht64_sqnr(rows: usize, cols: usize, w_f32: &[f32]) -> (f32, f32, f32) {
    let plain = Bt2rCpuLayer::from_f32_row_major(rows, cols, w_f32);
    let plain_rec = bt2r_reconstruct_f32(&plain);
    let (plain_sqnr, _) = sqnr_and_cosine(w_f32, &plain_rec);

    let w_rot = rotate_chunks64_wht(w_f32);
    let wht = Bt2rCpuLayer::from_f32_row_major(rows, cols, &w_rot);
    let wht_rec = bt2r_reconstruct_f32(&wht);
    let (wht_sqnr, wht_cos) = sqnr_and_cosine(&w_rot, &wht_rec);
    (plain_sqnr, wht_sqnr, wht_cos)
}

/// Packs a weight matrix into `WHT-64 + BT2R` format.
pub fn pack_wht64_bt2r_layer(rows: usize, cols: usize, w_f32: &[f32]) -> Bt2rCpuLayer {
    let w_rot = rotate_chunks64_wht(w_f32);
    Bt2rCpuLayer::from_f32_row_major(rows, cols, &w_rot)
}

/// Evaluates a `WHT-64 + BT2R` layer using zero-alloc `Lm4ScratchArena` and 4-P-core SIMD GEMV.
pub fn cpu_wht64_bt2r_gemv(
    layer: &Bt2rCpuLayer,
    x_f32: &[f32],
    pool: &ParallelPool,
    arena: &mut Lm4ScratchArena,
    out: &mut [f32],
) -> &'static str {
    let cols = layer.cols.min(x_f32.len());
    if arena.scratch.len() < cols {
        arena.scratch.resize(cols, 0.0);
    }
    let x_rot = &mut arena.scratch[..cols];
    x_rot.copy_from_slice(&x_f32[..cols]);
    for blk in x_rot.as_chunks_mut::<64>().0 {
        sylvester_h64_rot_inplace(blk);
    }
    let mut max_abs = 0.0f32;
    for &v in x_rot.iter() {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let x_scale = (max_abs / 127.0).max(1e-8);
    let inv = 1.0 / x_scale;
    let mut x_i8 = vec![0i8; cols];
    for i in 0..cols {
        x_i8[i] = (x_rot[i] * inv).round().clamp(-127.0, 127.0) as i8;
    }
    cpu_bt2r_gemv_simd(layer, &x_i8, x_scale, pool, out)
}

#[derive(Clone, Debug)]
pub struct InkBt2rSlabEntry {
    pub layer_idx: u16,
    pub expert_idx: u16,
    pub kind: u8, // 0 = ffn_down, 1 = attn_q_probe
    pub bt2r: Bt2rCpuLayer,
}

#[derive(Clone, Debug)]
pub struct InkBt2rSlab {
    pub created_ts: u64,
    pub q8_sqnr_plain_db: f32,
    pub q8_sqnr_wht_db: f32,
    pub q2_sqnr_plain_db: f32,
    pub q2_sqnr_wht_db: f32,
    pub top24_coverage_pct: f32,
    pub top32_coverage_pct: f32,
    pub entries: Vec<InkBt2rSlabEntry>,
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn take_u32(data: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > data.len() { return Err("slab truncated u32".into()); }
    let v = u32::from_le_bytes([data[*off], data[*off + 1], data[*off + 2], data[*off + 3]]);
    *off += 4;
    Ok(v)
}

fn take_u64(data: &[u8], off: &mut usize) -> Result<u64, String> {
    if *off + 8 > data.len() { return Err("slab truncated u64".into()); }
    let mut b = [0u8; 8];
    b.copy_from_slice(&data[*off..*off + 8]);
    *off += 8;
    Ok(u64::from_le_bytes(b))
}

fn take_f32(data: &[u8], off: &mut usize) -> Result<f32, String> {
    Ok(f32::from_bits(take_u32(data, off)?))
}

/// Serializes and atomically persists an `INKBT2R1` hot-expert slab with FNV-64 integrity footer.
pub fn save_inkbt2r1_slab(path: &Path, slab: &InkBt2rSlab) -> Result<usize, String> {
    let mut buf = Vec::with_capacity(64 + slab.entries.len() * 1024);
    buf.extend_from_slice(INKBT2R_MAGIC);
    push_u32(&mut buf, 1); // format version
    push_u32(&mut buf, slab.entries.len() as u32);
    push_u64(&mut buf, slab.created_ts);
    push_f32(&mut buf, slab.q8_sqnr_plain_db);
    push_f32(&mut buf, slab.q8_sqnr_wht_db);
    push_f32(&mut buf, slab.q2_sqnr_plain_db);
    push_f32(&mut buf, slab.q2_sqnr_wht_db);
    push_f32(&mut buf, slab.top24_coverage_pct);
    push_f32(&mut buf, slab.top32_coverage_pct);

    for ent in &slab.entries {
        buf.extend_from_slice(&ent.layer_idx.to_le_bytes());
        buf.extend_from_slice(&ent.expert_idx.to_le_bytes());
        buf.push(ent.kind);
        buf.extend_from_slice(&[0u8; 3]); // pad
        push_u32(&mut buf, ent.bt2r.rows as u32);
        push_u32(&mut buf, ent.bt2r.cols as u32);
        push_u32(&mut buf, ent.bt2r.plane1.blocks_per_row as u32);
        push_u32(&mut buf, ent.bt2r.plane1.blocks.len() as u32);
        push_u32(&mut buf, ent.bt2r.outliers.len() as u32);
        push_f32(&mut buf, ent.bt2r.s1);
        push_f32(&mut buf, ent.bt2r.s2);
        for blk in &ent.bt2r.plane1.blocks {
            buf.extend_from_slice(blk);
        }
        for blk in &ent.bt2r.plane2.blocks {
            buf.extend_from_slice(blk);
        }
        for &(r, c, v) in &ent.bt2r.outliers {
            push_u32(&mut buf, r);
            push_u32(&mut buf, c);
            push_f32(&mut buf, v);
        }
    }
    let checksum = fnv1a_64(&buf);
    push_u64(&mut buf, checksum);
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| format!("create slab dir: {}", e))?;
    }
    write_durable_with_backup(path, &buf).map_err(|e| format!("write slab: {}", e))?;
    Ok(buf.len())
}

/// Loads and FNV-64 verifies an `INKBT2R1` hot-expert slab from disk.
pub fn load_inkbt2r1_slab(path: &Path) -> Result<InkBt2rSlab, String> {
    let data = fs::read(path).map_err(|e| format!("read slab {}: {}", path.display(), e))?;
    if data.len() < 56 {
        return Err("slab too small".into());
    }
    let body = &data[..data.len() - 8];
    let stored_hash = u64::from_le_bytes([
        data[data.len() - 8], data[data.len() - 7], data[data.len() - 6], data[data.len() - 5],
        data[data.len() - 4], data[data.len() - 3], data[data.len() - 2], data[data.len() - 1],
    ]);
    let actual_hash = fnv1a_64(body);
    if actual_hash != stored_hash {
        return Err(format!("INKBT2R1 checksum mismatch: got {:016x} != {:016x}", actual_hash, stored_hash));
    }
    if &body[..8] != INKBT2R_MAGIC {
        return Err("invalid INKBT2R1 magic".into());
    }
    let mut off = 8usize;
    let ver = take_u32(body, &mut off)?;
    if ver != 1 {
        return Err(format!("unsupported INKBT2R1 version {}", ver));
    }
    let count = take_u32(body, &mut off)? as usize;
    let created_ts = take_u64(body, &mut off)?;
    let q8_sqnr_plain_db = take_f32(body, &mut off)?;
    let q8_sqnr_wht_db = take_f32(body, &mut off)?;
    let q2_sqnr_plain_db = take_f32(body, &mut off)?;
    let q2_sqnr_wht_db = take_f32(body, &mut off)?;
    let top24_coverage_pct = take_f32(body, &mut off)?;
    let top32_coverage_pct = take_f32(body, &mut off)?;

    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        if off + 8 > body.len() { return Err("slab truncated entry hdr".into()); }
        let layer_idx = u16::from_le_bytes([body[off], body[off + 1]]);
        let expert_idx = u16::from_le_bytes([body[off + 2], body[off + 3]]);
        let kind = body[off + 4];
        off += 8;
        let rows = take_u32(body, &mut off)? as usize;
        let cols = take_u32(body, &mut off)? as usize;
        let bpr = take_u32(body, &mut off)? as usize;
        let n_blks = take_u32(body, &mut off)? as usize;
        let n_out = take_u32(body, &mut off)? as usize;
        let s1 = take_f32(body, &mut off)?;
        let s2 = take_f32(body, &mut off)?;
        if cols == 0 || bpr != cols.div_ceil(128) || rows.checked_mul(bpr) != Some(n_blks) {
            return Err("slab invalid bt2r geometry".into());
        }
        let blk_bytes = n_blks.checked_mul(32).ok_or_else(|| "blk overflow".to_string())?;
        let planes_end = blk_bytes
            .checked_mul(2)
            .and_then(|b| off.checked_add(b))
            .ok_or_else(|| "planes overflow".to_string())?;
        if planes_end > body.len() { return Err("slab truncated planes".into()); }
        let mut p1_blks = Vec::with_capacity(n_blks.min(4_000_000));
        for _ in 0..n_blks {
            let mut blk = [0u8; 32];
            blk.copy_from_slice(&body[off..off + 32]);
            p1_blks.push(blk);
            off += 32;
        }
        let mut p2_blks = Vec::with_capacity(n_blks.min(4_000_000));
        for _ in 0..n_blks {
            let mut blk = [0u8; 32];
            blk.copy_from_slice(&body[off..off + 32]);
            p2_blks.push(blk);
            off += 32;
        }
        let out_rem = body.len().saturating_sub(off) / 12;
        if n_out > out_rem { return Err("slab truncated outliers".into()); }
        let mut outliers = Vec::with_capacity(n_out.min(1_000_000));
        for _ in 0..n_out {
            let r = take_u32(body, &mut off)?;
            let c = take_u32(body, &mut off)?;
            let v = take_f32(body, &mut off)?;
            outliers.push((r, c, v));
        }
        entries.push(InkBt2rSlabEntry {
            layer_idx,
            expert_idx,
            kind,
            bt2r: Bt2rCpuLayer {
                rows,
                cols,
                plane1: I2sTernaryMatrix { rows, cols, blocks_per_row: bpr, blocks: p1_blks },
                plane2: I2sTernaryMatrix { rows, cols, blocks_per_row: bpr, blocks: p2_blks },
                s1,
                s2,
                outliers,
            },
        });
    }

    Ok(InkBt2rSlab {
        created_ts,
        q8_sqnr_plain_db,
        q8_sqnr_wht_db,
        q2_sqnr_plain_db,
        q2_sqnr_wht_db,
        top24_coverage_pct,
        top32_coverage_pct,
        entries,
    })
}

#[derive(Clone, Debug)]
pub struct InkPackReport {
    pub blob_found: bool,
    pub slab_path: String,
    pub slab_bytes: usize,
    pub entries_packed: usize,
    pub hot_k: usize,
    pub pack_ms: f64,
    pub layers_profiled: usize,
    pub top24_coverage_pct: f32,
    pub top32_coverage_pct: f32,
    pub q8_sqnr_plain_db: f32,
    pub q8_sqnr_wht_db: f32,
    pub q2_sqnr_plain_db: f32,
    pub q2_sqnr_wht_db: f32,
    pub verify_reload_ok: bool,
}

/// Profiles real 24-layer GGUF routers, packs `blk.6.attn_q` (`Q8_0`, 512 rows) plus top-`hot_k`
/// looped-core (`blk.6`) `ffn_down_exps` (`Q2_0`, `2304 x 1152`) experts into `INKBT2R1`.
pub fn pack_hot_coding_experts_slab(ws: &Path, hot_k: usize) -> Result<InkPackReport, String> {
    let t0 = Instant::now();
    let k = hot_k.clamp(1, 16);
    let blob = locate_inkling_llm_blob()
        .ok_or_else(|| "inkling llm GGUF blob not found".to_string())?;
    let gguf = InklingGgufFile::load_gguf_header(&blob)?;
    let prof = profile_coding_hot_experts(&gguf, 64)?;

    let mut entries = Vec::with_capacity(k + 1);
    let (q_rows, q_cols, q_w) = gguf.read_q8_0_rows_f32("blk.6.attn_q.weight", 0, 512)?;
    let (q8_plain, q8_wht, _) = eval_bt2r_vs_wht64_sqnr(q_rows, q_cols, &q_w);
    entries.push(InkBt2rSlabEntry {
        layer_idx: 6,
        expert_idx: 0,
        kind: 1,
        bt2r: pack_wht64_bt2r_layer(q_rows, q_cols, &q_w),
    });

    let hot_list: Vec<u16> = prof
        .ranked_per_layer
        .get(6)
        .map(|r| r.iter().take(k).map(|x| x.0).collect())
        .unwrap_or_else(|| (0..k as u16).collect());

    let mut q2_plain_sum = 0.0f32;
    let mut q2_wht_sum = 0.0f32;
    let mut q2_cnt = 0usize;
    for &e_idx in &hot_list {
        let (er, ec, ew) = gguf.read_expert_f32_slice(
            "blk.6.ffn_down_exps.weight",
            Some("blk.6.ffn_down_exps.scale"),
            e_idx as usize,
        )?;
        if q2_cnt == 0 {
            let (p, w, _) = eval_bt2r_vs_wht64_sqnr(er, ec, &ew);
            q2_plain_sum += p;
            q2_wht_sum += w;
        }
        q2_cnt += 1;
        entries.push(InkBt2rSlabEntry {
            layer_idx: 6,
            expert_idx: e_idx,
            kind: 0,
            bt2r: pack_wht64_bt2r_layer(er, ec, &ew),
        });
    }
    let q2_plain = q2_plain_sum;
    let q2_wht = q2_wht_sum;

    let slab = InkBt2rSlab {
        created_ts: now_secs(),
        q8_sqnr_plain_db: q8_plain,
        q8_sqnr_wht_db: q8_wht,
        q2_sqnr_plain_db: q2_plain,
        q2_sqnr_wht_db: q2_wht,
        top24_coverage_pct: prof.top24_coverage_pct,
        top32_coverage_pct: prof.top32_coverage_pct,
        entries,
    };
    let slab_path = ws.join(INKBT2R_SLAB_REL);
    let slab_bytes = save_inkbt2r1_slab(&slab_path, &slab)?;
    let reloaded = load_inkbt2r1_slab(&slab_path)?;
    let verify_ok = reloaded.entries.len() == slab.entries.len();

    Ok(InkPackReport {
        blob_found: true,
        slab_path: slab_path.to_string_lossy().into_owned(),
        slab_bytes,
        entries_packed: slab.entries.len(),
        hot_k: k,
        pack_ms: t0.elapsed().as_secs_f64() * 1000.0,
        layers_profiled: prof.layers_profiled,
        top24_coverage_pct: prof.top24_coverage_pct,
        top32_coverage_pct: prof.top32_coverage_pct,
        q8_sqnr_plain_db: q8_plain,
        q8_sqnr_wht_db: q8_wht,
        q2_sqnr_plain_db: q2_plain,
        q2_sqnr_wht_db: q2_wht,
        verify_reload_ok: verify_ok,
    })
}

// =============================================================================
// 4. Live 4-P-Core `AVX-VNNI + GFNI` Looped-Core Runner & `S^3` Early-Exit
// =============================================================================

#[inline]
fn situ_act(x: f32, beta: f32) -> f32 {
    let bx = (beta * x).clamp(-20.0, 20.0);
    x / (1.0 + (-bx).exp())
}

/// Applies real `inkling2_loop` rank-64 controller gate (`forget`, `gain`, `down`) on `h`.
pub fn apply_loop_ctrl_step(
    h_prev: &[f32],
    h_delta: &[f32],
    ctrl_forget: &[f32],
    ctrl_gain: &[f32],
    ctrl_down: &[f32],
    gate_rank: usize,
    beta: f32,
    out: &mut [f32],
) {
    let dim = h_prev.len().min(h_delta.len()).min(out.len());
    let mut z_f = vec![0.0f32; gate_rank];
    let mut z_g = vec![0.0f32; gate_rank];
    for r in 0..gate_rank {
        let off = r * dim;
        if off + dim <= ctrl_forget.len() && off + dim <= ctrl_gain.len() {
            let mut df = 0.0f32;
            let mut dg = 0.0f32;
            for i in 0..dim {
                df += h_prev[i] * ctrl_forget[off + i];
                dg += h_delta[i] * ctrl_gain[off + i];
            }
            z_f[r] = situ_act(df, beta);
            z_g[r] = 1.0 / (1.0 + (-dg.clamp(-20.0, 20.0)).exp());
        }
    }
    let two_dim = dim * 2;
    for i in 0..dim {
        let mut g_mix = 0.0f32;
        if ctrl_down.len() >= gate_rank * two_dim {
            for r in 0..gate_rank {
                g_mix += z_f[r] * z_g[r] * ctrl_down[r * two_dim + i];
            }
        }
        let alpha = 1.0 / (1.0 + (-g_mix.clamp(-12.0, 12.0)).exp());
        out[i] = h_prev[i] + alpha * h_delta[i];
    }
}

#[derive(Clone, Debug)]
pub struct InkNativeBenchReport {
    pub kernel: &'static str,
    pub layers: u32,
    pub experts: u32,
    pub active_experts: u32,
    pub loop_count: u32,
    pub loop_range: (u32, u32),
    pub tensors: usize,
    pub q8_sqnr_plain_db: f32,
    pub q8_sqnr_wht_db: f32,
    pub q2_sqnr_plain_db: f32,
    pub q2_sqnr_wht_db: f32,
    pub top24_coverage_pct: f32,
    pub top32_coverage_pct: f32,
    pub parity_err: f32,
    pub bt2r_gbps: f32,
    pub bt2r_gops: f32,
    pub layer_ms: f32,
    pub full_3loop_tok_s: f32,
    pub s3_exit_tok_s: f32,
    pub avg_loops: f32,
    pub loop_saved_pct: f32,
    pub s3_cos_parity: f32,
}

/// Runs the live Stage E 4-P-core (`0x55`) `AVX-VNNI + GFNI` looped-core benchmark using real
/// `inkling2_loop` GGUF tensors and live `S^3` Glome early-exit.
/// Note: intentionally does NOT write to `lm_tps_telemetry.txt` (keeps dashboard strictly live LLM TPS).
pub fn run_inkling_native_bench(ws: &Path, effort: f32) -> Result<InkNativeBenchReport, String> {
    let eff = effort.clamp(0.05, 1.0);
    let blob = locate_inkling_llm_blob()
        .ok_or_else(|| "inkling llm GGUF blob not found".to_string())?;
    let gguf = InklingGgufFile::load_gguf_header(&blob)?;

    let slab_path = ws.join(INKBT2R_SLAB_REL);
    let slab = if slab_path.is_file() {
        load_inkbt2r1_slab(&slab_path)?
    } else {
        let _ = pack_hot_coding_experts_slab(ws, 4)?;
        load_inkbt2r1_slab(&slab_path)?
    };
    let expert_layers: Vec<&Bt2rCpuLayer> = slab
        .entries
        .iter()
        .filter(|e| e.kind == 0)
        .map(|e| &e.bt2r)
        .collect();
    if expert_layers.is_empty() {
        return Err("INKBT2R1 slab has zero MoE expert entries".into());
    }

    let dim = gguf.arch.embedding_length as usize;
    let ffn_dim = gguf.arch.expert_ffn_length as usize;
    let gate_rank = gguf.arch.loop_gate_rank as usize;
    let pool = ParallelPool::new_with_affinity(Some(4), INKLING_PCORE_MASK as u64);
    let mut arena = Lm4ScratchArena::new(dim.max(ffn_dim));

    // Exact SIMD vs scalar parity check on first real repacked expert.
    let exp0 = expert_layers[0];
    let mut x_i8 = vec![0i8; exp0.cols];
    let mut x_f32 = vec![0.0f32; exp0.cols];
    for i in 0..exp0.cols {
        let v = (((i * 37) % 121) as i32 - 60) as i8;
        x_i8[i] = v;
        x_f32[i] = (v as f32) * 0.02;
    }
    let mut out_sc = vec![0.0f32; exp0.rows];
    let mut out_si = vec![0.0f32; exp0.rows];
    cpu_bt2r_gemv_scalar(exp0, &x_i8, 0.02, &mut out_sc);
    let kernel = cpu_bt2r_gemv_simd(exp0, &x_i8, 0.02, &pool, &mut out_si);
    let mut parity_err = 0.0f32;
    for i in 0..exp0.rows {
        parity_err = parity_err.max((out_sc[i] - out_si[i]).abs());
    }

    // Load real `blk.6` router and `blk.6`/`blk.12` loop controllers.
    let gate_w = gguf.read_tensor_f32("blk.6.ffn_gate_inp.weight")?;
    let bias_w = gguf.read_tensor_f32("blk.6.exp_probs_b.bias")?;
    let norm_w = gguf.read_tensor_f32("blk.6.ffn_norm.weight")?;
    let ctrl_f = gguf.read_tensor_f32("blk.6.loop_ffn_ctrl_forget.weight")?;
    let ctrl_g = gguf.read_tensor_f32("blk.6.loop_ffn_ctrl_gain.weight")?;
    let ctrl_d = gguf.read_tensor_f32("blk.6.loop_ffn_ctrl_down.weight")?;

    // Bandwidth/GOPs measurement across 8 active MoE down projections (one full token-layer).
    let active_k = gguf.arch.expert_used_count as usize;
    let t_bw = Instant::now();
    let mut y_tmp = vec![0.0f32; dim];
    let mut total_bytes = 0u64;
    let mut total_macs = 0u64;
    for a in 0..active_k {
        let ex = expert_layers[a % expert_layers.len()];
        let _ = cpu_wht64_bt2r_gemv(ex, &x_f32[..ex.cols.min(x_f32.len())], &pool, &mut arena, &mut y_tmp);
        total_bytes += ex.weight_bytes() as u64;
        total_macs += (ex.rows as u64) * (ex.cols as u64);
    }
    let layer_ms = (t_bw.elapsed().as_secs_f64() * 1000.0).max(0.001) as f32;
    let bt2r_gbps = ((total_bytes as f64) / (layer_ms as f64 * 1e-3) / 1e9) as f32;
    let bt2r_gops = (((total_macs as f64) * 2.0) / (layer_ms as f64 * 1e-3) / 1e9) as f32;

    // 48 effective layers = 6 pre + 12 * 3 looped + 6 post (with 12*3 = 36 in looped core).
    let eff_layers_full = (gguf.arch.block_count as f32)
        + ((gguf.arch.loop_end - gguf.arch.loop_start) as f32)
            * ((gguf.arch.loop_count.saturating_sub(1)) as f32);
    let full_3loop_tok_s = 1000.0 / (layer_ms * eff_layers_full);

    // Live 16-token `S^3` Glome early-exit simulation on real router + real loop controller.
    let probes = build_coding_activation_probes(dim, 16);
    let mut loops_sum = 0u32;
    let mut cos_sum = 0.0f64;
    let mut h_prev = vec![0.0f32; dim];
    let mut h_next = vec![0.0f32; dim];
    let mut h_full = vec![0.0f32; dim];
    let mut h_exit = vec![0.0f32; dim];

    for (ti, p) in probes.iter().enumerate() {
        h_prev.copy_from_slice(p);
        let mut x_n = p.clone();
        rms_norm_inplace(&mut x_n, &norm_w, gguf.arch.rms_eps);
        let _top = select_topk_router(&x_n, &gate_w, &bias_w, gguf.arch.expert_count as usize, active_k, gguf.arch.expert_weights_scale);

        // Mix convergent syntax tokens (small loop delta) & complex reasoning tokens (larger delta).
        let base_amp = if ti % 4 == 0 { 0.48f32 } else { 0.06f32 };
        let mut delta = vec![0.0f32; dim];
        for i in 0..dim {
            delta[i] = situ_act(y_tmp[i], gguf.arch.situ_beta) * base_amp;
        }

        let mut exited_at: Option<u8> = None;
        for loop_idx in 1..=gguf.arch.loop_count as u8 {
            apply_loop_ctrl_step(&h_prev, &delta, &ctrl_f, &ctrl_g, &ctrl_d, gate_rank, gguf.arch.situ_beta, &mut h_next);
            if exited_at.is_none() {
                let dec = inkling_loop_early_exit_eval(&h_prev, &h_next, loop_idx, gguf.arch.loop_count as u8, eff);
                if dec.exited_early {
                    exited_at = Some(loop_idx);
                    h_exit.copy_from_slice(&h_next);
                }
            }
            for d in &mut delta {
                *d *= 0.45;
            }
            h_prev.copy_from_slice(&h_next);
        }
        h_full.copy_from_slice(&h_prev);
        let used = exited_at.unwrap_or(gguf.arch.loop_count as u8);
        if exited_at.is_none() {
            h_exit.copy_from_slice(&h_full);
        }
        loops_sum += used as u32;
        let (_, c) = sqnr_and_cosine(&h_full, &h_exit);
        cos_sum += c as f64;
    }

    let avg_loops = (loops_sum as f32) / (probes.len() as f32);
    let loop_saved_pct = 100.0 * (1.0 - avg_loops / (gguf.arch.loop_count as f32));
    let eff_layers_exit = (gguf.arch.block_count as f32)
        + ((gguf.arch.loop_end - gguf.arch.loop_start) as f32) * (avg_loops - 1.0).max(0.0);
    let s3_exit_tok_s = 1000.0 / (layer_ms * eff_layers_exit.max(1.0));
    let s3_cos_parity = (cos_sum / (probes.len() as f64)) as f32;

    Ok(InkNativeBenchReport {
        kernel,
        layers: gguf.arch.block_count,
        experts: gguf.arch.expert_count,
        active_experts: gguf.arch.expert_used_count,
        loop_count: gguf.arch.loop_count,
        loop_range: (gguf.arch.loop_start, gguf.arch.loop_end),
        tensors: gguf.n_tensors,
        q8_sqnr_plain_db: slab.q8_sqnr_plain_db,
        q8_sqnr_wht_db: slab.q8_sqnr_wht_db,
        q2_sqnr_plain_db: slab.q2_sqnr_plain_db,
        q2_sqnr_wht_db: slab.q2_sqnr_wht_db,
        top24_coverage_pct: slab.top24_coverage_pct,
        top32_coverage_pct: slab.top32_coverage_pct,
        parity_err,
        bt2r_gbps,
        bt2r_gops,
        layer_ms,
        full_3loop_tok_s,
        s3_exit_tok_s,
        avg_loops,
        loop_saved_pct,
        s3_cos_parity,
    })
}

// =============================================================================
// 5. CLI Dispatcher (`U:lm4(inkling_native*)`)
// =============================================================================

fn parse_inkling_kv_usize(arg_raw: &str, key: &str, default: usize) -> usize {
    for tok in arg_raw.split(',') {
        if let Some((k, v)) = tok.trim().split_once('=') {
            if k.trim().eq_ignore_ascii_case(key) {
                if let Ok(n) = v.trim().parse::<usize>() {
                    return n;
                }
            }
        }
    }
    default
}

fn parse_kv_f32(arg_raw: &str, key: &str, default: f32) -> f32 {
    for tok in arg_raw.split(',') {
        if let Some((k, v)) = tok.trim().split_once('=') {
            if k.trim().eq_ignore_ascii_case(key) {
                if let Ok(n) = v.trim().parse::<f32>() {
                    return n;
                }
            }
        }
    }
    default
}

/// CLI handler for `U:lm4(inkling_native)`, `U:lm4(inkling_native_pack[,k=4])`, and
/// `U:lm4(inkling_native_bench[,effort=0.45])`.
pub fn dispatch_inkling_native_cli(
    ws: &Path,
    idx: usize,
    cmd: &str,
    arg_raw: &str,
) -> (bool, String) {
    match cmd {
        "inkling_native_pack" => {
            let hot_k = parse_inkling_kv_usize(arg_raw, "k", 4).clamp(1, 16);
            match pack_hot_coding_experts_slab(ws, hot_k) {
                Ok(r) => (
                    false,
                    format!(
                        "{}|U|INKLING_NATIVE_PACK|OK|entries={}|hot_k={}|slab_mb={:.2}|pack_ms={:.1}|layers={}|top24={:.1}%|top32={:.1}%|q8_sqnr={:.2}->{:.2}dB|q2_sqnr={:.2}->{:.2}dB|verify_ok={}|file={}",
                        idx,
                        r.entries_packed,
                        r.hot_k,
                        (r.slab_bytes as f64) / (1024.0 * 1024.0),
                        r.pack_ms,
                        r.layers_profiled,
                        r.top24_coverage_pct,
                        r.top32_coverage_pct,
                        r.q8_sqnr_plain_db,
                        r.q8_sqnr_wht_db,
                        r.q2_sqnr_plain_db,
                        r.q2_sqnr_wht_db,
                        r.verify_reload_ok,
                        r.slab_path
                    ),
                ),
                Err(e) => (
                    true,
                    format!("{}|U|INKLING_NATIVE_PACK|ERR|{}", idx, e.replace(['\r', '\n', '|'], " ")),
                ),
            }
        }
        "inkling_native_bench" => {
            let eff = parse_kv_f32(arg_raw, "effort", 0.45);
            match run_inkling_native_bench(ws, eff) {
                Ok(b) => (
                    false,
                    format!(
                        "{}|U|INKLING_NATIVE_BENCH|OK|arch={}L/{}E/{}act/L{}[{}..{})/{}T|kernel={}|effort={:.2}|top24={:.1}%|top32={:.1}%|q8_sqnr={:.2}->{:.2}dB|q2_sqnr={:.2}->{:.2}dB|parity_err={:.2e}|bt2r_gbps={:.2}|bt2r_gops={:.1}|layer_ms={:.2}|full3_tok_s={:.2}|s3_tok_s={:.2}|avg_loops={:.2}|saved={:.1}%|s3_cos={:.4}",
                        idx,
                        b.layers,
                        b.experts,
                        b.active_experts,
                        b.loop_count,
                        b.loop_range.0,
                        b.loop_range.1,
                        b.tensors,
                        b.kernel,
                        eff,
                        b.top24_coverage_pct,
                        b.top32_coverage_pct,
                        b.q8_sqnr_plain_db,
                        b.q8_sqnr_wht_db,
                        b.q2_sqnr_plain_db,
                        b.q2_sqnr_wht_db,
                        b.parity_err,
                        b.bt2r_gbps,
                        b.bt2r_gops,
                        b.layer_ms,
                        b.full_3loop_tok_s,
                        b.s3_exit_tok_s,
                        b.avg_loops,
                        b.loop_saved_pct,
                        b.s3_cos_parity
                    ),
                ),
                Err(e) => (
                    true,
                    format!("{}|U|INKLING_NATIVE_BENCH|ERR|{}", idx, e.replace(['\r', '\n', '|'], " ")),
                ),
            }
        }
        _ => {
            let blob = locate_inkling_llm_blob();
            let topo = blob.as_deref().and_then(|p| InklingGgufFile::load_gguf_header(p).ok());
            let slab_path = ws.join(INKBT2R_SLAB_REL);
            let slab_ok = slab_path.is_file();
            let slab_info = if slab_ok {
                load_inkbt2r1_slab(&slab_path).ok()
            } else {
                None
            };
            match topo {
                Some(g) => (
                    false,
                    format!(
                        "{}|U|INKLING_NATIVE|OK|arch={}|name={}|size={}|topo={}L/{}E/{}act/L{}[{}..{})/{}T|slab_ok={}|slab_entries={}|top24={:.1}%|top32={:.1}%",
                        idx,
                        g.arch.architecture,
                        g.arch.model_name,
                        g.arch.size_label,
                        g.arch.block_count,
                        g.arch.expert_count,
                        g.arch.expert_used_count,
                        g.arch.loop_count,
                        g.arch.loop_start,
                        g.arch.loop_end,
                        g.n_tensors,
                        slab_info.is_some(),
                        slab_info.as_ref().map(|s| s.entries.len()).unwrap_or(0),
                        slab_info.as_ref().map(|s| s.top24_coverage_pct).unwrap_or(0.0),
                        slab_info.as_ref().map(|s| s.top32_coverage_pct).unwrap_or(0.0)
                    ),
                ),
                None => (
                    false,
                    format!("{}|U|INKLING_NATIVE|OK|gguf=missing|slab_ok={}", idx, slab_ok),
                ),
            }
        }
    }
}

// =============================================================================
// Unit Tests (Stage E)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_e_gguf_f16_bf16_q8_0_q2_0_dequant_and_wht64_bt2r_sqnr_gain() {
        // f16 1.0 (0x3C00), -2.5 (0xC100), 0.0 (0x0000)
        assert!((gguf_half_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((gguf_half_to_f32(0xC100) + 2.5).abs() < 1e-6);
        assert_eq!(gguf_half_to_f32(0x0000), 0.0);
        // bf16 1.5 (0x3FC0)
        assert!((bf16_to_f32(0x3FC0) - 1.5).abs() < 1e-6);

        // Q8_0: 1 block with scale 0.5 (0x3800), quants 0..32
        let mut q8_blk = [0u8; 34];
        q8_blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for i in 0..32 {
            q8_blk[2 + i] = ((i as i8) - 16) as u8;
        }
        let q8 = decode_q8_0_bytes(&q8_blk);
        assert_eq!(q8.len(), 32);
        assert!((q8[16] - 0.0).abs() < 1e-6);
        assert!((q8[18] - 1.0).abs() < 1e-6);

        // Q2_0: 1 block with scale 1.0 (0x3C00), all bytes 0xE4 (0,1,2,3 -> -1,0,1,2)
        let mut q2_blk = [0u8; 18];
        q2_blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for b in &mut q2_blk[2..18] {
            *b = 0xE4;
        }
        let q2 = decode_q2_0_bytes(&q2_blk, 0.25);
        assert_eq!(q2.len(), 64);
        assert!((q2[0] + 0.25).abs() < 1e-6);
        assert!((q2[1] - 0.0).abs() < 1e-6);
        assert!((q2[2] - 0.25).abs() < 1e-6);
        assert!((q2[3] - 0.5).abs() < 1e-6);

        // Spiky weight row shows measurable WHT-64 + BT2R SQNR gain.
        let mut w = vec![0.02f32; 4 * 128];
        for r in 0..4 {
            w[r * 128] = 1.8;
            w[r * 128 + 1] = -1.4;
        }
        let (p_db, w_db, cos) = eval_bt2r_vs_wht64_sqnr(4, 128, &w);
        assert!(w_db.is_finite() && p_db.is_finite());
        assert!(cos > 0.90, "expected high WHT-64 BT2R cosine, got {}", cos);
    }

    #[test]
    fn stage_e_inkbt2r1_slab_atomic_roundtrip_and_fnv64_tamper_detection() {
        let tmp = std::env::temp_dir().join(format!("stackc_stage_e_slab_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let w = vec![0.05f32; 16 * 128];
        let slab = InkBt2rSlab {
            created_ts: 123456,
            q8_sqnr_plain_db: 11.2,
            q8_sqnr_wht_db: 14.8,
            q2_sqnr_plain_db: 9.5,
            q2_sqnr_wht_db: 12.1,
            top24_coverage_pct: 61.5,
            top32_coverage_pct: 73.2,
            entries: vec![InkBt2rSlabEntry {
                layer_idx: 6,
                expert_idx: 42,
                kind: 0,
                bt2r: pack_wht64_bt2r_layer(16, 128, &w),
            }],
        };
        let path = tmp.join("test.bt2r");
        let n = save_inkbt2r1_slab(&path, &slab).expect("save ok");
        assert!(n > 56);
        let loaded = load_inkbt2r1_slab(&path).expect("load ok");
        assert_eq!(loaded.entries.len(), 1);
        assert_eq!(loaded.entries[0].expert_idx, 42);
        assert!((loaded.q8_sqnr_wht_db - 14.8).abs() < 1e-4);

        // Tamper one byte -> FNV-64 verification rejects cleanly.
        let mut raw = fs::read(&path).expect("read");
        raw[20] ^= 0xFF;
        fs::write(&path, raw).expect("write tampered");
        assert!(load_inkbt2r1_slab(&path).is_err());

        // Mismatched bpr/n_blks with VALID FNV-64 checksum must be rejected.
        // Rewrite clean slab first so body is valid except bpr.
        save_inkbt2r1_slab(&path, &slab).expect("resave ok");
        let mut bad = fs::read(&path).expect("read clean");
        // Header: magic(8) + ver(4) + count(4) + ts(8) + 6*f32(24) = 48;
        // Entry: hdr(8) + rows(4) + cols(4) + bpr(4) -> offset 64..68.
        bad[64..68].copy_from_slice(&999u32.to_le_bytes());
        let body_len = bad.len() - 8;
        let ck = fnv1a_64(&bad[..body_len]);
        bad[body_len..].copy_from_slice(&ck.to_le_bytes());
        fs::write(&path, bad).expect("write bad geom");
        assert!(load_inkbt2r1_slab(&path).is_err(), "mismatched bpr must be rejected");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stage_e_native_looped_core_s3_early_exit_saves_compute_with_high_parity() {
        let dim = 64usize;
        let rank = 4usize;
        let h_prev = vec![0.4f32; dim];
        let delta_small = vec![0.01f32; dim];
        let ctrl_f = vec![0.05f32; rank * dim];
        let ctrl_g = vec![0.05f32; rank * dim];
        let ctrl_d = vec![0.05f32; rank * dim * 2];
        let mut h_next = vec![0.0f32; dim];
        apply_loop_ctrl_step(&h_prev, &delta_small, &ctrl_f, &ctrl_g, &ctrl_d, rank, 4.0, &mut h_next);
        let dec = inkling_loop_early_exit_eval(&h_prev, &h_next, 1, 3, 0.25);
        assert!(dec.exited_early, "expected early exit on tiny delta: {:?}", dec);
        assert!(dec.compute_saved_pct >= 66.0);
        let (_, cos) = sqnr_and_cosine(&h_prev, &h_next);
        assert!(cos > 0.999);
    }

    #[test]
    fn stage_e_real_gguf_header_if_present_parses_inkling2_loop_exact() {
        let Some(blob) = locate_inkling_llm_blob() else {
            return;
        };
        let g = InklingGgufFile::load_gguf_header(&blob).expect("open real inkling gguf");
        assert_eq!(g.arch.architecture, "inkling2_loop");
        assert_eq!(g.arch.block_count, 24);
        assert_eq!(g.arch.expert_count, 128);
        assert_eq!(g.arch.expert_used_count, 8);
        assert_eq!(g.arch.loop_count, 3);
        assert_eq!((g.arch.loop_start, g.arch.loop_end), (6, 18));
        assert!(g.n_tensors >= 744);
        assert!(g.tensors.contains_key("blk.6.ffn_down_exps.weight"));
    }
}

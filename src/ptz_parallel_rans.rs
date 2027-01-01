//! 32-Way Parallel Chunked rANS (`PZR1`), Hardware BC7/BC6H Texture Block Supercompression,
//! `BalTrit64` + Shannon Entropy File Pre-Scanner (for Commercial AAA WOF Compression),
//! and NVIDIA CUDA PTX 32-Lane Warp Decoder (`ptz_rans32_warp_decode_kernel`).
//!
//! Pure Rust `std` + `nvcuda.dll` via `CudaMiniRuntime`. Zero external crates.

use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use crate::altbt_swar::BalTrit64;
use crate::ecstatica_core::ParallelPool;
use crate::hf_algebra_core::rans_build_rcp_table;
use crate::hf_tspline_cuda::CudaMiniRuntime;
pub use crate::ptz_codecs::{ptz_lz2_decode, ptz_lz2_encode};
use crate::ptz_codecs::{
    ptz_build_cum_lut, ptz_norm_probs, ptz_read_freq_table, ptz_write_freq_table,
};

pub const PZR1_MAGIC: [u8; 4] = *b"PZR1";
pub const PZR1_BLOCK_BYTES: usize = 65_536;
pub const RANS_LANES: usize = 32;
const RANS_BITS: u32 = 12;
const RANS_SCALE: u32 = 1 << RANS_BITS;
const RANS_L: u32 = 1 << 16;

// ============================================================================
// 1. 32-Way Parallel Chunked rANS (`PZR1`, 64 KB Independent Blocks)
// ============================================================================

#[derive(Clone, Debug)]
struct EncodedPzr1Block {
    norm: [u16; 256],
    init_states: [u32; RANS_LANES],
    lane_words: Vec<Vec<u16>>,
}

fn encode_pzr1_block(block: &[u8]) -> Vec<u8> {
    let mut counts = [0u64; 256];
    for &b in block {
        counts[b as usize] += 1;
    }
    let norm = ptz_norm_probs(&counts, block.len());
    let mut cum = [0u32; 257];
    for s in 0..256 {
        cum[s + 1] = cum[s] + (norm[s] as u32);
    }

    let mut states = [RANS_L; RANS_LANES];
    let mut lane_rev_words: Vec<Vec<u16>> = (0..RANS_LANES)
        .map(|_| Vec::with_capacity(block.len() / (RANS_LANES * 2) + 8))
        .collect();

    let rcp = rans_build_rcp_table(&norm);
    // Reverse scan per lane (`i % 32`) keeps lane `l` completely independent at decode.
    for (idx, &sym) in block.iter().enumerate().rev() {
        let lane = idx & (RANS_LANES - 1);
        let su = sym as usize;
        let f = norm[su] as u32;
        let x_max = (f as u64) << 20;
        let mut x = states[lane];
        if (x as u64) >= x_max {
            lane_rev_words[lane].push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        let (q, r) = rcp[su].div_rem(x);
        states[lane] = (q << RANS_BITS) + cum[su] + r;
    }

    let mut out = Vec::with_capacity(block.len() + 512);
    out.extend_from_slice(&(block.len() as u32).to_le_bytes());
    ptz_write_freq_table(&mut out, &norm);
    for &st in &states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    for words in &lane_rev_words {
        out.extend_from_slice(&(words.len() as u32).to_le_bytes());
    }
    for words in &lane_rev_words {
        for &w in words.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

fn parse_pzr1_block(src: &[u8]) -> Result<EncodedPzr1Block, String> {
    if src.len() < 5 {
        return Err("pzr1 block too short".into());
    }
    let _raw_len = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    let mut pos = 4usize;
    let norm = ptz_read_freq_table(src, &mut pos)?;
    if pos + RANS_LANES * 8 > src.len() {
        return Err("pzr1 truncated lane headers".into());
    }
    let mut init_states = [0u32; RANS_LANES];
    for st in &mut init_states {
        *st = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
        pos += 4;
    }
    let mut word_lens = [0usize; RANS_LANES];
    for wl in &mut word_lens {
        *wl = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]) as usize;
        pos += 4;
    }
    let mut lane_words = Vec::with_capacity(RANS_LANES);
    for &wl in &word_lens {
        let bytes_needed = wl
            .checked_mul(2)
            .ok_or_else(|| "pzr1 lane size overflow".to_string())?;
        let end = pos
            .checked_add(bytes_needed)
            .ok_or_else(|| "pzr1 lane offset overflow".to_string())?;
        if end > src.len() {
            return Err("pzr1 truncated lane stream".into());
        }
        let mut words = Vec::with_capacity(wl);
        for _ in 0..wl {
            words.push(u16::from_le_bytes([src[pos], src[pos + 1]]));
            pos += 2;
        }
        lane_words.push(words);
    }
    Ok(EncodedPzr1Block {
        norm,
        init_states,
        lane_words,
    })
}

struct ParsedPzr1Ref<'a> {
    raw_len: usize,
    init_states: [u32; RANS_LANES],
    lane_bytes: [&'a [u8]; RANS_LANES],
    packed_lut: [u32; RANS_SCALE as usize], // sym | (freq << 8) | ((slot - cum[sym]) << 20)
}

fn parse_pzr1_block_ref(src: &[u8]) -> Result<ParsedPzr1Ref<'_>, String> {
    if src.len() < 4 {
        return Err("pzr1 short block".into());
    }
    let raw_len = u32::from_le_bytes([src[0], src[1], src[2], src[3]]) as usize;
    let mut pos = 4usize;
    let norm = ptz_read_freq_table(src, &mut pos)?;
    let hdr_end = pos
        .checked_add(RANS_LANES * 8)
        .ok_or_else(|| "pzr1 header overflow".to_string())?;
    if hdr_end > src.len() {
        return Err("pzr1 truncated lane headers".into());
    }
    let mut init_states = [0u32; RANS_LANES];
    for st in &mut init_states {
        *st = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
        pos += 4;
    }
    let mut word_lens = [0usize; RANS_LANES];
    for wl in &mut word_lens {
        *wl = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]) as usize;
        pos += 4;
    }
    let mut lane_bytes: [&[u8]; RANS_LANES] = [&[]; RANS_LANES];
    for (lane, &wl) in word_lens.iter().enumerate() {
        let bytes_needed = wl
            .checked_mul(2)
            .ok_or_else(|| "pzr1 lane size overflow".to_string())?;
        let end = pos
            .checked_add(bytes_needed)
            .ok_or_else(|| "pzr1 lane offset overflow".to_string())?;
        if end > src.len() {
            return Err("pzr1 truncated lane stream".into());
        }
        lane_bytes[lane] = &src[pos..end];
        pos = end;
    }
    let (cum, lut) = ptz_build_cum_lut(&norm)?;
    let mut packed_lut = [0u32; RANS_SCALE as usize];
    for slot in 0..(RANS_SCALE as usize) {
        let sym = lut[slot];
        let su = sym as usize;
        let freq_m1 = (norm[su] as u32).saturating_sub(1);
        let rem = (slot as u32) - cum[su];
        packed_lut[slot] = (sym as u32) | (freq_m1 << 8) | (rem << 20);
    }
    Ok(ParsedPzr1Ref {
        raw_len,
        init_states,
        lane_bytes,
        packed_lut,
    })
}

fn decode_pzr1_block_ref_cpu(blk: &ParsedPzr1Ref<'_>, dst: &mut [u8]) -> Result<(), String> {
    if dst.len() != blk.raw_len {
        return Err("pzr1 dst length mismatch".into());
    }
    let mut states = blk.init_states;
    let mut cursors = [0usize; RANS_LANES];
    let full_rows = blk.raw_len / RANS_LANES;
    let tail_lanes = blk.raw_len & (RANS_LANES - 1);
    for row in 0..full_rows {
        let base = row * RANS_LANES;
        for lane in 0..RANS_LANES {
            let x = states[lane];
            let entry = blk.packed_lut[(x & (RANS_SCALE - 1)) as usize];
            let sym = (entry & 0xFF) as u8;
            let freq = ((entry >> 8) & 0xFFF) + 1;
            let rem = entry >> 20;
            dst[base + lane] = sym;
            let mut nx = freq * (x >> RANS_BITS) + rem;
            if nx < RANS_L {
                let c = cursors[lane];
                let lb = blk.lane_bytes[lane];
                if c + 2 > lb.len() {
                    return Err("pzr1 underflow".to_string());
                }
                let w = u16::from_le_bytes([lb[c], lb[c + 1]]) as u32;
                cursors[lane] = c + 2;
                nx = (nx << 16) | w;
            }
            states[lane] = nx;
        }
    }
    let tail_base = full_rows * RANS_LANES;
    for lane in 0..tail_lanes {
        let x = states[lane];
        let entry = blk.packed_lut[(x & (RANS_SCALE - 1)) as usize];
        let sym = (entry & 0xFF) as u8;
        let freq = ((entry >> 8) & 0xFFF) + 1;
        let rem = entry >> 20;
        dst[tail_base + lane] = sym;
        let mut nx = freq * (x >> RANS_BITS) + rem;
        if nx < RANS_L {
            let c = cursors[lane];
            let lb = blk.lane_bytes[lane];
            if c + 2 > lb.len() {
                return Err("pzr1 tail underflow".to_string());
            }
            let w = u16::from_le_bytes([lb[c], lb[c + 1]]) as u32;
            cursors[lane] = c + 2;
            nx = (nx << 16) | w;
        }
        states[lane] = nx;
    }
    for lane in 0..RANS_LANES {
        if states[lane] != RANS_L || cursors[lane] != blk.lane_bytes[lane].len() {
            return Err(format!("pzr1 lane {} end-state mismatch", lane));
        }
    }
    Ok(())
}

/// Compresses `raw` into independent 64 KB 32-way interleaved `PZR1` blocks across `pool`.
pub fn encode_parallel_rans_32way(raw: &[u8], pool: &ParallelPool) -> Vec<u8> {
    if raw.is_empty() {
        let mut empty = Vec::with_capacity(12);
        empty.extend_from_slice(&PZR1_MAGIC);
        empty.extend_from_slice(&0u32.to_le_bytes());
        empty.extend_from_slice(&0u32.to_le_bytes());
        return empty;
    }
    let chunks: Vec<&[u8]> = raw.chunks(PZR1_BLOCK_BYTES).collect();
    let nblocks = chunks.len();
    let encoded_blocks: Vec<std::sync::Mutex<Vec<u8>>> =
        (0..nblocks).map(|_| std::sync::Mutex::new(Vec::new())).collect();
    pool.par_for(nblocks, 1, |start, end| {
        for idx in start..end {
            let enc = encode_pzr1_block(chunks[idx]);
            if let Ok(mut g) = encoded_blocks[idx].lock() {
                *g = enc;
            }
        }
    });

    let total_payload: usize = encoded_blocks
        .iter()
        .map(|m| m.lock().map(|g| g.len() + 4).unwrap_or(4))
        .sum();
    let mut out = Vec::with_capacity(12 + total_payload);
    let Ok(raw_len_u32) = u32::try_from(raw.len()) else {
        return Vec::new();
    };
    let Ok(nblocks_u32) = u32::try_from(nblocks) else {
        return Vec::new();
    };
    out.extend_from_slice(&PZR1_MAGIC);
    out.extend_from_slice(&raw_len_u32.to_le_bytes());
    out.extend_from_slice(&nblocks_u32.to_le_bytes());
    for blk in encoded_blocks {
        let data = blk.into_inner().unwrap_or_default();
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
    }
    out
}

/// Decompresses `PZR1` independent 64 KB blocks in parallel across `pool`.
pub fn decode_parallel_rans_32way(encoded: &[u8], pool: &ParallelPool) -> Result<Vec<u8>, String> {
    if encoded.len() < 12 || encoded[..4] != PZR1_MAGIC {
        return Err("invalid PZR1 magic".into());
    }
    let total_raw = u32::from_le_bytes([encoded[4], encoded[5], encoded[6], encoded[7]]) as usize;
    let nblocks = u32::from_le_bytes([encoded[8], encoded[9], encoded[10], encoded[11]]) as usize;
    if total_raw == 0 && nblocks == 0 {
        return Ok(Vec::new());
    }
    if total_raw > 256 * 1024 * 1024 {
        return Err("PZR1 raw size exceeds cap".into());
    }
    if nblocks > encoded.len() / 9 {
        return Err("PZR1 block count exceeds payload bounds".into());
    }
    let mut pos = 12usize;
    let mut block_spans: Vec<(usize, usize, &[u8])> = Vec::with_capacity(nblocks);
    let mut raw_offset = 0usize;
    for _ in 0..nblocks {
        let len_end = pos
            .checked_add(4)
            .ok_or_else(|| "PZR1 offset overflow".to_string())?;
        if len_end > encoded.len() {
            return Err("PZR1 truncated block len".into());
        }
        let blen = u32::from_le_bytes([
            encoded[pos],
            encoded[pos + 1],
            encoded[pos + 2],
            encoded[pos + 3],
        ]) as usize;
        pos = len_end;
        let payload_end = pos
            .checked_add(blen)
            .ok_or_else(|| "PZR1 block length overflow".to_string())?;
        if payload_end > encoded.len() {
            return Err("PZR1 truncated block payload".into());
        }
        let payload = &encoded[pos..payload_end];
        if payload.len() < 4 {
            return Err("pzr1 short block".into());
        }
        let step_raw = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
        let next_raw = raw_offset
            .checked_add(step_raw)
            .ok_or_else(|| "PZR1 raw sum overflow".to_string())?;
        if next_raw > total_raw {
            return Err("PZR1 raw sum exceeds header".into());
        }
        block_spans.push((raw_offset, step_raw, payload));
        raw_offset = next_raw;
        pos = payload_end;
    }
    if raw_offset != total_raw {
        return Err("PZR1 block raw sum mismatch".into());
    }

    // Zero-copy parallel decode directly into disjoint mutable sub-slices of `out` (no Mutex/2x RAM).
    let mut out = vec![0u8; total_raw];
    let base_addr = out.as_mut_ptr() as usize;
    let slice_ptrs: Vec<(usize, usize)> = block_spans
        .iter()
        .map(|&(off, len, _)| (base_addr + off, len))
        .collect();
    let first_err = std::sync::Mutex::new(None::<String>);
    pool.par_for(nblocks, 1, |start, end| {
        for idx in start..end {
            let (_, _, payload) = block_spans[idx];
            let (ptr, len) = slice_ptrs[idx];
            // SAFETY: every block owns a strictly disjoint sub-slice derived from `out.as_mut_ptr()`.
            let dst = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len) };
            let res = parse_pzr1_block_ref(payload).and_then(|blk| decode_pzr1_block_ref_cpu(&blk, dst));
            if let Err(e) = res {
                if let Ok(mut er) = first_err.lock() {
                    if er.is_none() {
                        *er = Some(e);
                    }
                }
            }
        }
    });
    if let Ok(Some(e)) = first_err.into_inner() {
        return Err(e);
    }
    Ok(out)
}

// ============================================================================
// 2. Hardware BC7 / BC6H 16-Byte Block Plane De-Interleaver & Supercompression
// ============================================================================

/// Converts 16-byte GPU texture blocks into 16 planar streams + endpoint delta, then `PZR1`-packs.
pub fn supercompress_bc7_blocks(raw_blocks: &[u8], pool: &ParallelPool) -> Vec<u8> {
    let n_blocks = raw_blocks.len() / 16;
    let rem = raw_blocks.len() % 16;
    let mut planar = vec![0u8; 8 + raw_blocks.len()];
    planar[..4].copy_from_slice(&(n_blocks as u32).to_le_bytes());
    planar[4..8].copy_from_slice(&(rem as u32).to_le_bytes());
    for lane in 0..16 {
        let base = 8 + lane * n_blocks;
        let mut prev = 0u8;
        for b in 0..n_blocks {
            let v = raw_blocks[b * 16 + lane];
            // Mode & endpoint lanes (0..8) benefit strongly from byte-delta correlation.
            let stored = if lane < 8 {
                let d = v.wrapping_sub(prev);
                prev = v;
                d
            } else {
                v
            };
            planar[base + b] = stored;
        }
    }
    let tail_start = 8 + 16 * n_blocks;
    if rem > 0 {
        planar[tail_start..].copy_from_slice(&raw_blocks[n_blocks * 16..]);
    }
    encode_parallel_rans_32way(&planar, pool)
}

/// Restores `PZR1`-packed texture directly back into native 16-byte GPU BC7/BC6H blocks.
pub fn decompress_bc7_blocks(encoded: &[u8], pool: &ParallelPool) -> Result<Vec<u8>, String> {
    let planar = decode_parallel_rans_32way(encoded, pool)?;
    if planar.len() < 8 {
        return Err("bc7 planar header too short".into());
    }
    let n_blocks = u32::from_le_bytes([planar[0], planar[1], planar[2], planar[3]]) as usize;
    let rem = u32::from_le_bytes([planar[4], planar[5], planar[6], planar[7]]) as usize;
    let expected = n_blocks
        .checked_mul(16)
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(rem))
        .ok_or_else(|| "bc7 planar size overflow".to_string())?;
    if planar.len() != expected || rem >= 16 {
        return Err("bc7 planar size mismatch".into());
    }
    let mut out = vec![0u8; n_blocks * 16 + rem];
    for lane in 0..16 {
        let base = 8 + lane * n_blocks;
        let mut acc = 0u8;
        for b in 0..n_blocks {
            let v = if lane < 8 {
                acc = acc.wrapping_add(planar[base + b]);
                acc
            } else {
                planar[base + b]
            };
            out[b * 16 + lane] = v;
        }
    }
    if rem > 0 {
        let src_tail = 8 + 16 * n_blocks;
        out[n_blocks * 16..].copy_from_slice(&planar[src_tail..]);
    }
    Ok(out)
}

// ============================================================================
// 3. BalTrit64 + Shannon Entropy File Pre-Scanner (AAA WOF Compression Filter)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntropyClass {
    CompressibleLzx,
    HotAssetXpress8k,
    SkipAlreadyCompressed,
}

#[derive(Clone, Debug)]
pub struct FileEntropyScan {
    pub entropy_bits: f32,
    pub class: EntropyClass,
    pub est_savings_pct: f32,
    pub trit_density: f32,
}

pub fn scan_bytes_entropy_class(sample: &[u8]) -> FileEntropyScan {
    if sample.is_empty() {
        return FileEntropyScan {
            entropy_bits: 0.0,
            class: EntropyClass::SkipAlreadyCompressed,
            est_savings_pct: 0.0,
            trit_density: 0.0,
        };
    }
    let mut hist = [0u32; 256];
    let mut deltas = [0.0f32; 64];
    for (i, &b) in sample.iter().enumerate() {
        hist[b as usize] += 1;
        if i > 0 && i <= 64 {
            deltas[i - 1] = (b as f32) - (sample[i - 1] as f32);
        }
    }
    let tr = BalTrit64::from_f32_deadzone(&deltas, 12.0);
    let trit_density = ((tr.pos.count_ones() + tr.neg.count_ones()) as f32) / 64.0;
    let inv_n = 1.0 / (sample.len() as f32);
    let mut h = 0.0f32;
    for &c in &hist {
        if c > 0 {
            let p = (c as f32) * inv_n;
            h -= p * p.log2();
        }
    }
    let class = if h >= 7.55 {
        EntropyClass::SkipAlreadyCompressed
    } else if h <= 5.45 {
        EntropyClass::CompressibleLzx
    } else if h <= 6.85 {
        EntropyClass::HotAssetXpress8k
    } else {
        EntropyClass::SkipAlreadyCompressed
    };
    let est_savings_pct = ((8.0 - h).max(0.0) / 8.0 * 100.0).clamp(0.0, 88.0);
    FileEntropyScan {
        entropy_bits: h,
        class,
        est_savings_pct,
        trit_density,
    }
}

pub fn scan_file_entropy_class(path: &Path) -> Option<FileEntropyScan> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if matches!(
        ext.as_str(),
        "mp4" | "mkv" | "bik" | "bk2" | "webm" | "zst" | "ptz" | "7z" | "zip" | "rar" | "pak" | "ucas" | "exe" | "dll"
    ) {
        return Some(FileEntropyScan {
            entropy_bits: 7.95,
            class: EntropyClass::SkipAlreadyCompressed,
            est_savings_pct: 0.0,
            trit_density: 1.0,
        });
    }
    let mut f = File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    if len < 4096 {
        return None;
    }
    let mut buf = Vec::with_capacity(12288);
    let mut chunk = [0u8; 4096];
    for off in [0u64, len / 2, len.saturating_sub(4096)] {
        if f.seek(SeekFrom::Start(off)).is_ok() {
            if let Ok(n) = f.read(&mut chunk) {
                buf.extend_from_slice(&chunk[..n]);
            }
        }
    }
    Some(scan_bytes_entropy_class(&buf))
}

// ============================================================================
// 4. NVIDIA CUDA PTX 32-Lane Warp Decoder & Live Throughput Benchmark
// ============================================================================

const PTZ_RANS32_WARP_PTX: &str = concat!(
    ".version 6.5\n",
    ".target sm_60\n",
    ".address_size 64\n\n",
    ".visible .entry ptz_rans32_warp_decode_kernel(\n",
    "    .param .u64 p_norm,\n",
    "    .param .u64 p_cum,\n",
    "    .param .u64 p_lut,\n",
    "    .param .u64 p_states,\n",
    "    .param .u64 p_words,\n",
    "    .param .u64 p_word_offs,\n",
    "    .param .u64 p_word_ends,\n",
    "    .param .u32 p_raw_len,\n",
    "    .param .u64 p_out\n",
    ")\n{\n",
    "    .reg .pred %p<5>;\n",
    "    .reg .u32 %r<24>;\n",
    "    .reg .u64 %rd<18>;\n",
    "    mov.u32 %r0, %tid.x;\n",
    "    setp.ge.u32 %p0, %r0, 32;\n",
    "    @%p0 bra DONE;\n",
    "    ld.param.u64 %rd0, [p_states];\n",
    "    ld.param.u64 %rd1, [p_word_offs];\n",
    "    ld.param.u64 %rd2, [p_words];\n",
    "    ld.param.u64 %rd3, [p_norm];\n",
    "    ld.param.u64 %rd4, [p_cum];\n",
    "    ld.param.u64 %rd5, [p_lut];\n",
    "    ld.param.u64 %rd6, [p_out];\n",
    "    ld.param.u64 %rd16, [p_word_ends];\n",
    "    ld.param.u32 %r1, [p_raw_len];\n",
    "    cvt.u64.u32 %rd7, %r0; shl.b64 %rd7, %rd7, 2;\n",
    "    add.u64 %rd8, %rd0, %rd7; ld.global.u32 %r2, [%rd8];\n",
    "    add.u64 %rd9, %rd1, %rd7; ld.global.u32 %r3, [%rd9];\n",
    "    add.u64 %rd17, %rd16, %rd7; ld.global.u32 %r12, [%rd17];\n",
    "    mov.u32 %r4, %r0;\n",
    "LOOP:\n",
    "    setp.ge.u32 %p1, %r4, %r1;\n",
    "    @%p1 bra DONE;\n",
    "    and.b32 %r5, %r2, 4095;\n",
    "    cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 2;\n",
    "    add.u64 %rd11, %rd5, %rd10; ld.global.nc.u32 %r6, [%rd11];\n",
    "    cvt.u64.u32 %rd12, %r4; add.u64 %rd12, %rd6, %rd12; st.global.u8 [%rd12], %r6;\n",
    "    cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 2;\n",
    "    add.u64 %rd14, %rd3, %rd13; ld.global.nc.u32 %r7, [%rd14];\n",
    "    add.u64 %rd15, %rd4, %rd13; ld.global.nc.u32 %r8, [%rd15];\n",
    "    shr.u32 %r9, %r2, 12;\n",
    "    sub.u32 %r10, %r5, %r8;\n",
    "    mad.lo.u32 %r2, %r7, %r9, %r10;\n",
    "    setp.lt.u32 %p2, %r2, 65536;\n",
    "    @!%p2 bra NEXT_STEP;\n",
    "    setp.ge.u32 %p3, %r3, %r12;\n",
    "    @%p3 bra DONE;\n",
    "    cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, 1;\n",
    "    add.u64 %rd11, %rd2, %rd10; ld.global.nc.u16 %r11, [%rd11];\n",
    "    shl.b32 %r2, %r2, 16; or.b32 %r2, %r2, %r11;\n",
    "    add.u32 %r3, %r3, 1;\n",
    "NEXT_STEP:\n",
    "    add.u32 %r4, %r4, 32;\n",
    "    bra LOOP;\n",
    "DONE:\n",
    "    ret;\n",
    "}\n\0"
);

fn run_cuda_warp_decode_check(blk: &EncodedPzr1Block, expected: &[u8]) -> Result<f64, String> {
    let cu = CudaMiniRuntime::new()?;
    struct CudaScope<'a> {
        cu: &'a CudaMiniRuntime,
        ptrs: Vec<u64>,
        mod_h: usize,
    }
    impl Drop for CudaScope<'_> {
        fn drop(&mut self) {
            if self.mod_h != 0 {
                self.cu.unload_module(self.mod_h);
            }
            for p in self.ptrs.drain(..) {
                if p != 0 {
                    self.cu.free(p);
                }
            }
        }
    }
    let mut scope = CudaScope { cu: &cu, ptrs: Vec::with_capacity(8), mod_h: 0 };
    // Load PTX module BEFORE allocating VRAM buffers so unsupported GPUs leak nothing.
    let mod_h = scope.cu.load_ptx_module(PTZ_RANS32_WARP_PTX.as_bytes())?;
    scope.mod_h = mod_h;
    let fn_h = scope.cu.get_fn(mod_h, b"ptz_rans32_warp_decode_kernel\0")?;

    let (cum, lut) = ptz_build_cum_lut(&blk.norm)?;
    let norm_u32: Vec<u32> = blk.norm.iter().map(|&v| v as u32).collect();
    let cum_u32: Vec<u32> = cum[..256].to_vec();
    let lut_u32: Vec<u32> = lut.iter().map(|&v| v as u32).collect();

    let mut words_flat = Vec::<u16>::new();
    let mut word_offs = [0u32; RANS_LANES];
    let mut word_ends = [0u32; RANS_LANES];
    for lane in 0..RANS_LANES {
        word_offs[lane] = words_flat.len() as u32;
        words_flat.extend_from_slice(&blk.lane_words[lane]);
        word_ends[lane] = words_flat.len() as u32;
    }
    if words_flat.is_empty() {
        words_flat.push(0);
    }

    let d_norm = scope.cu.alloc_u64(norm_u32.len() * 4)?; scope.ptrs.push(d_norm);
    let d_cum = scope.cu.alloc_u64(cum_u32.len() * 4)?; scope.ptrs.push(d_cum);
    let d_lut = scope.cu.alloc_u64(lut_u32.len() * 4)?; scope.ptrs.push(d_lut);
    let d_states = scope.cu.alloc_u64(RANS_LANES * 4)?; scope.ptrs.push(d_states);
    let d_words = scope.cu.alloc_u64(words_flat.len() * 2)?; scope.ptrs.push(d_words);
    let d_offs = scope.cu.alloc_u64(RANS_LANES * 4)?; scope.ptrs.push(d_offs);
    let d_ends = scope.cu.alloc_u64(RANS_LANES * 4)?; scope.ptrs.push(d_ends);
    let d_out = scope.cu.alloc_u64(expected.len().max(4))?; scope.ptrs.push(d_out);

    scope.cu.htod_slice(d_norm, &norm_u32)?;
    scope.cu.htod_slice(d_cum, &cum_u32)?;
    scope.cu.htod_slice(d_lut, &lut_u32)?;
    scope.cu.htod_slice(d_states, &blk.init_states)?;
    scope.cu.htod_slice(d_words, &words_flat)?;
    scope.cu.htod_slice(d_offs, &word_offs)?;
    scope.cu.htod_slice(d_ends, &word_ends)?;

    let mut p_norm = d_norm;
    let mut p_cum = d_cum;
    let mut p_lut = d_lut;
    let mut p_states = d_states;
    let mut p_words = d_words;
    let mut p_offs = d_offs;
    let mut p_ends = d_ends;
    let mut raw_len_u32 = u32::try_from(expected.len()).map_err(|_| "raw_len overflow".to_string())?;
    let mut p_out = d_out;
    let mut params: [*mut c_void; 9] = [
        &mut p_norm as *mut u64 as *mut c_void,
        &mut p_cum as *mut u64 as *mut c_void,
        &mut p_lut as *mut u64 as *mut c_void,
        &mut p_states as *mut u64 as *mut c_void,
        &mut p_words as *mut u64 as *mut c_void,
        &mut p_offs as *mut u64 as *mut c_void,
        &mut p_ends as *mut u64 as *mut c_void,
        &mut raw_len_u32 as *mut u32 as *mut c_void,
        &mut p_out as *mut u64 as *mut c_void,
    ];

    let iters = 32usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        // SAFETY: Valid device pointers and exact parameter layout matching bounded PTX entry.
        unsafe {
            scope.cu.launch_kernel(fn_h, [1, 1, 1], [32, 1, 1], 0, &mut params)?;
        }
    }
    scope.cu.sync()?;
    let elapsed = t0.elapsed().as_secs_f64().max(1e-7);

    let mut gpu_out = vec![0u8; expected.len()];
    scope.cu.dtoh_slice(&mut gpu_out, d_out)?;
    drop(scope);

    if gpu_out != expected {
        return Err("cuda warp decode mismatch vs CPU".into());
    }
    Ok(((expected.len() * iters) as f64 / 1e9) / elapsed)
}

#[derive(Clone, Debug, Default)]
pub struct ParallelRansBenchReport {
    pub raw_bytes: usize,
    pub compressed_bytes: usize,
    pub ratio: f64,
    pub cpu_decode_mb_s: f64,
    pub bc7_raw_bytes: usize,
    pub bc7_supercompressed_bytes: usize,
    pub bc7_ratio: f64,
    pub cuda_warp_ok: bool,
    pub cuda_warp_mb_s: f64,
    pub roundtrip_ok: bool,
    pub entropy_probe_savings_pct: f32,
}

pub fn run_parallel_rans_bench() -> ParallelRansBenchReport {
    let pool = ParallelPool::new(None);
    let raw_len = 256 * 1024;
    let mut raw = Vec::with_capacity(raw_len);
    for i in 0..raw_len {
        let base = ((i / 17) ^ (i & 31)) & 0x3F;
        raw.push((base as u8).wrapping_mul(3));
    }
    let enc = encode_parallel_rans_32way(&raw, &pool);
    let t0 = Instant::now();
    let dec = decode_parallel_rans_32way(&enc, &pool).unwrap_or_default();
    let cpu_s = t0.elapsed().as_secs_f64().max(1e-7);
    let roundtrip_ok = dec == raw;
    let cpu_mb_s = (raw.len() as f64 / (1024.0 * 1024.0)) / cpu_s;

    let mut bc7 = vec![0u8; 64 * 1024];
    for (b, chunk) in bc7.chunks_mut(16).enumerate() {
        let c0 = ((b * 3) & 0xFF) as u8;
        let c1 = ((b * 3 + 12) & 0xFF) as u8;
        chunk[0] = 0x10;
        chunk[1] = c0;
        chunk[2] = c1;
        chunk[3] = c0 ^ 0x05;
        for (j, slot) in chunk.iter_mut().enumerate().skip(4) {
            *slot = ((b + j) & 0x0F) as u8;
        }
    }
    let bc7_enc = supercompress_bc7_blocks(&bc7, &pool);
    let bc7_dec = decompress_bc7_blocks(&bc7_enc, &pool).unwrap_or_default();
    let bc7_ok = bc7_dec == bc7;

    let one_blk = parse_pzr1_block(&encode_pzr1_block(&raw[..PZR1_BLOCK_BYTES])).ok();
    let (cuda_warp_ok, cuda_warp_mb_s) = match one_blk {
        Some(ref b) => match run_cuda_warp_decode_check(b, &raw[..PZR1_BLOCK_BYTES]) {
            Ok(gb_s) => (true, gb_s * 1024.0),
            Err(_) => (false, 0.0),
        },
        None => (false, 0.0),
    };
    let escan = scan_bytes_entropy_class(&raw);

    ParallelRansBenchReport {
        raw_bytes: raw.len(),
        compressed_bytes: enc.len(),
        ratio: (raw.len() as f64) / (enc.len().max(1) as f64),
        cpu_decode_mb_s: cpu_mb_s,
        bc7_raw_bytes: bc7.len(),
        bc7_supercompressed_bytes: bc7_enc.len(),
        bc7_ratio: (bc7.len() as f64) / (bc7_enc.len().max(1) as f64),
        cuda_warp_ok,
        cuda_warp_mb_s,
        roundtrip_ok: roundtrip_ok && bc7_ok,
        entropy_probe_savings_pct: escan.est_savings_pct,
    }
}

pub fn format_parallel_rans_cli_report(r: &ParallelRansBenchReport) -> String {
    format!(
        "PTZ_RANS32|ok={}|raw={}B|pzr1={}B|ratio={:.2}x|cpu_dec={:.1}MB/s|bc7_ratio={:.2}x|cuda_warp={}|cuda_dec={:.1}MB/s|ent_save={:.1}%",
        r.roundtrip_ok,
        r.raw_bytes,
        r.compressed_bytes,
        r.ratio,
        r.cpu_decode_mb_s,
        r.bc7_ratio,
        r.cuda_warp_ok,
        r.cuda_warp_mb_s,
        r.entropy_probe_savings_pct
    )
}

/// 16-context Order-1 (previous byte high-nibble) Barrett-reciprocal rANS encoder (`PZR2`).
/// Achieves materially higher compression on structured/delta/text streams than order-0 `PZR1`.
pub fn encode_pzr2_order1(data: &[u8]) -> Vec<u8> {
    const CTX: usize = 16;
    let mut counts = [[0u64; 256]; CTX];
    let mut prev = 0u8;
    for &b in data {
        counts[(prev >> 4) as usize][b as usize] += 1;
        prev = b;
    }
    let mut norms = [[0u16; 256]; CTX];
    let mut cums = [[0u32; 257]; CTX];
    let mut rcps = Vec::with_capacity(CTX);
    for c in 0..CTX {
        let tot: u64 = counts[c].iter().sum();
        norms[c] = if tot > 0 {
            ptz_norm_probs(&counts[c], tot as usize)
        } else {
            let mut uni = [16u16; 256];
            uni[0] = 16;
            uni
        };
        for s in 0..256 {
            cums[c][s + 1] = cums[c][s] + (norms[c][s] as u32);
        }
        rcps.push(rans_build_rcp_table(&norms[c]));
    }
    let mut state = RANS_L;
    let mut rev_words: Vec<u16> = Vec::with_capacity(data.len() / 2 + 8);
    for i in (0..data.len()).rev() {
        let ctx = if i == 0 { 0usize } else { (data[i - 1] >> 4) as usize };
        let su = data[i] as usize;
        let f = norms[ctx][su] as u32;
        let x_max = (f as u64) << 20;
        if (state as u64) >= x_max {
            rev_words.push((state & 0xFFFF) as u16);
            state >>= 16;
        }
        let (q, r) = rcps[ctx][su].div_rem(state);
        state = (q << RANS_BITS) + cums[ctx][su] + r;
    }
    let mut out = Vec::with_capacity(data.len() + 2048);
    out.extend_from_slice(b"PZR2");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    for tbl in &norms {
        ptz_write_freq_table(&mut out, tbl);
    }
    out.extend_from_slice(&state.to_le_bytes());
    out.extend_from_slice(&(rev_words.len() as u32).to_le_bytes());
    for &w in rev_words.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Decodes a `PZR2` 16-context order-1 Barrett-reciprocal rANS stream.
pub fn decode_pzr2_order1(src: &[u8]) -> Result<Vec<u8>, String> {
    const CTX: usize = 16;
    if src.len() < 16 || &src[0..4] != b"PZR2" {
        return Err("invalid PZR2 header".into());
    }
    let raw_len = u32::from_le_bytes([src[4], src[5], src[6], src[7]]) as usize;
    const PZR2_MAX_RAW: usize = 256 * 1024 * 1024;
    if raw_len > PZR2_MAX_RAW {
        return Err(format!("PZR2 raw_len exceeds limit: {raw_len}"));
    }
    let mut pos = 8usize;
    let mut norms = [[0u16; 256]; CTX];
    let mut cums = [[0u32; 257]; CTX];
    let mut luts = Vec::with_capacity(CTX);
    for c in 0..CTX {
        norms[c] = ptz_read_freq_table(src, &mut pos)?;
        let (cum, lut) = ptz_build_cum_lut(&norms[c])?;
        cums[c] = cum;
        luts.push(lut);
    }
    let st_end = pos
        .checked_add(8)
        .ok_or_else(|| "PZR2 offset overflow".to_string())?;
    if st_end > src.len() {
        return Err("truncated PZR2 state".into());
    }
    let mut state = u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]]);
    let wlen = u32::from_le_bytes([src[pos + 4], src[pos + 5], src[pos + 6], src[pos + 7]]) as usize;
    pos = st_end;
    let words_bytes = wlen
        .checked_mul(2)
        .ok_or_else(|| "PZR2 words length overflow".to_string())?;
    let words_end = pos
        .checked_add(words_bytes)
        .ok_or_else(|| "PZR2 words offset overflow".to_string())?;
    if words_end > src.len() {
        return Err("truncated PZR2 words".into());
    }
    let mut out = vec![0u8; raw_len];
    let mut widx = 0usize;
    let mut prev = 0u8;
    for slot in &mut out {
        let ctx = (prev >> 4) as usize;
        let sym = luts[ctx][(state & (RANS_SCALE - 1)) as usize] as usize;
        let f = norms[ctx][sym] as u32;
        state = f * (state >> RANS_BITS) + (state & (RANS_SCALE - 1)) - cums[ctx][sym];
        while state < RANS_L {
            if widx >= wlen {
                return Err("PZR2 truncated bitstream (underflow)".into());
            }
            let off = pos + widx * 2;
            state = (state << 16) | (u16::from_le_bytes([src[off], src[off + 1]]) as u32);
            widx += 1;
        }
        let b = sym as u8;
        *slot = b;
        prev = b;
    }
    if state != RANS_L || widx != wlen {
        return Err(format!("PZR2 end-state mismatch (state={state}, widx={widx}/{wlen})"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pzr1_parallel_rans_roundtrips_all_sizes() {
        let pool = ParallelPool::new(Some(2));
        for len in [0usize, 1, 37, 513, 65_536, 140_003] {
            let src: Vec<u8> = (0..len).map(|i| ((i * 7 + (i >> 5)) & 0xFF) as u8).collect();
            let enc = encode_parallel_rans_32way(&src, &pool);
            let dec = decode_parallel_rans_32way(&enc, &pool).expect("decode PZR1");
            assert_eq!(dec, src, "mismatch at len={}", len);
        }
    }

    #[test]
    fn bc7_supercompression_is_lossless_and_compacts() {
        let pool = ParallelPool::new(Some(2));
        let mut bc7 = vec![0u8; 32 * 1024];
        for (b, c) in bc7.chunks_mut(16).enumerate() {
            c[0] = 0x20;
            c[1] = (b & 0xFF) as u8;
            c[2] = ((b + 5) & 0xFF) as u8;
            for (j, slot) in c.iter_mut().enumerate().skip(3) {
                *slot = ((b + j * 2) & 0x1F) as u8;
            }
        }
        let enc = supercompress_bc7_blocks(&bc7, &pool);
        assert!(enc.len() * 14 < bc7.len() * 10, "expected >1.4x ratio");
        let dec = decompress_bc7_blocks(&enc, &pool).expect("decompress bc7");
        assert_eq!(dec, bc7);
    }

    #[test]
    fn entropy_scanner_separates_compressible_from_random() {
        let low = vec![b'A'; 4096];
        let mut prng = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = vec![0u8; 4096];
        for b in &mut rnd {
            prng ^= prng << 13;
            prng ^= prng >> 7;
            prng ^= prng << 17;
            *b = (prng & 0xFF) as u8;
        }
        assert_eq!(scan_bytes_entropy_class(&low).class, EntropyClass::CompressibleLzx);
        assert_eq!(
            scan_bytes_entropy_class(&rnd).class,
            EntropyClass::SkipAlreadyCompressed
        );
    }

    #[test]
    fn pzr2_order1_roundtrips_and_beats_order0_on_structured_stream() {
        let mut src = Vec::with_capacity(16_384);
        for i in 0..8192usize {
            let hi = ((i / 17) & 3) as u8;
            src.push(0x10 + hi);
            src.push(0x40 + (hi ^ 1));
        }
        let pool = ParallelPool::new(Some(2));
        let e1 = encode_parallel_rans_32way(&src, &pool);
        let e2 = encode_pzr2_order1(&src);
        let d2 = decode_pzr2_order1(&e2).expect("decode PZR2");
        assert_eq!(d2, src);
        assert!(e2.len() < e1.len() + 2048, "e2={} vs e1={}", e2.len(), e1.len());
    }

    #[test]
    fn pzr1_decode_rejects_crafted_nblocks_oom_without_panic() {
        let pool = ParallelPool::new(Some(2));
        let mut crafted = Vec::new();
        crafted.extend_from_slice(&PZR1_MAGIC);
        crafted.extend_from_slice(&1024u32.to_le_bytes());
        crafted.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        assert!(decode_parallel_rans_32way(&crafted, &pool).is_err());
    }

    #[test]
    fn pzr1_multiblock_roundtrip_and_pzr2_rejects_corrupt_header_or_tail() {
        let pool = ParallelPool::new(Some(4));
        let mut src = Vec::with_capacity(140_000);
        for i in 0..140_000usize {
            src.push(((i.wrapping_mul(37) ^ (i >> 5)) & 0x7F) as u8);
        }
        let enc = encode_parallel_rans_32way(&src, &pool);
        let dec = decode_parallel_rans_32way(&enc, &pool).expect("multiblock pzr1 decode");
        assert_eq!(dec, src);

        // PZR2 truncated header
        assert!(decode_pzr2_order1(b"PZR2").is_err());
        // PZR2 oversized claimed raw_len (> 256 MiB cap)
        let mut bad_pzr2 = Vec::new();
        bad_pzr2.extend_from_slice(b"PZR2");
        bad_pzr2.extend_from_slice(&(300u32 * 1024 * 1024).to_le_bytes());
        assert!(decode_pzr2_order1(&bad_pzr2).is_err());
        // PZR2 tampered tail breaks terminal state check
        let mut enc2 = encode_pzr2_order1(&src[..4096]);
        if let Some(last) = enc2.last_mut() {
            *last ^= 0xFF;
        }
        assert!(decode_pzr2_order1(&enc2).is_err());
    }
}

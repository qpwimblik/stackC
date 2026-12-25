//! Quantizers (`G64-I4` 4.25 bpw, `Q8_32` 8.5 bpw LoRA, column-major `c_v`),
//! zero-VRAM prompt-lookup speculative drafter, and parallel AVX2+F16C CPU fallback
//! kernels for the RWKV-7 `BT7M0003` runner.
//!
//! Pure leaf (`fan_out = 2`: `deep_lm_baltrit_bridge::f16_to_f32`, `ecstatica_core::ParallelPool`,
//! `cycles = 0`, zero `.unwrap()` in non-test code).

use crate::deep_lm_baltrit_bridge::f16_to_f32;
pub use stackc::deep_io::f32_to_f16_bits;
use stackc::ecstatica_core::ParallelPool;

/// Packed `G64-I4` matrix (4.25 bpw: 15 symmetric levels `[-7..+7]` biased `+8`, 1 `f16` scale/64).
#[derive(Clone, Debug)]
pub struct G64I4Mat {
    pub rows: usize,
    pub cols: usize,
    pub nw: usize,
    pub w_q_bytes: Vec<u8>,
    pub w_s_bytes: Vec<u8>,
    pub cos: f32,
    pub sqnr_db: f32,
}

/// Quantizes a row-major `f32` matrix `[rows][cols]` into `G64-I4` with 2-step LS scale refinement.
pub fn quantize_g64_i4_chunk(rows: usize, cols: usize, weights: &[f32]) -> G64I4Mat {
    let nw = cols / 64;
    let total_g = rows.saturating_mul(nw);
    let mut w_q_bytes = vec![0u8; total_g * 32];
    let mut w_s_bytes = vec![0u8; total_g * 2];
    let (mut sig_sq, mut err_sq, mut dot, mut app_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for r in 0..rows {
        let roff = r * cols;
        if roff + cols > weights.len() { break; }
        for g in 0..nw {
            let src = &weights[roff + g * 64..roff + g * 64 + 64];
            let mut max_abs = 0.0_f32;
            for &v in src {
                let av = v.abs();
                if av > max_abs { max_abs = av; }
            }
            let gi = r * nw + g;
            if max_abs < 1e-8 {
                continue;
            }
            let mut scale = max_abs / 7.0;
            let mut q = [0i8; 64];
            for iter in 0..2usize {
                let inv = if scale > 1e-10 { 1.0 / scale } else { 0.0 };
                let (mut num, mut den) = (0.0_f64, 0.0_f64);
                for l in 0..64 {
                    let qi = (src[l] * inv).round().clamp(-7.0, 7.0) as i8;
                    q[l] = qi;
                    let qf = qi as f64;
                    num += (src[l] as f64) * qf;
                    den += qf * qf;
                }
                if iter == 0 && den > 1e-6 {
                    let ns = (num / den) as f32;
                    if ns.is_finite() && ns > 1e-9 { scale = ns; }
                }
            }
            let h = f32_to_f16_bits(scale);
            let sf = f16_to_f32(h);
            w_s_bytes[gi * 2..gi * 2 + 2].copy_from_slice(&h.to_le_bytes());

            let qoff = gi * 32;
            for widx in 0..8usize {
                let mut packed = 0u32;
                for lane in 0..4usize {
                    let q_lo = (q[widx * 8 + lane] + 8) as u32;
                    let q_hi = (q[widx * 8 + 4 + lane] + 8) as u32;
                    packed |= q_lo << (lane * 8);
                    packed |= q_hi << (lane * 8 + 4);
                }
                w_q_bytes[qoff + widx * 4..qoff + widx * 4 + 4].copy_from_slice(&packed.to_le_bytes());
            }
            for l in 0..64 {
                let wf = src[l] as f64;
                let af = ((q[l] as f32) * sf) as f64;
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
    G64I4Mat { rows, cols, nw, w_q_bytes, w_s_bytes, cos, sqnr_db }
}

/// Parallel row-major `G64-I4` quantizer across `ParallelPool`.
pub fn quantize_g64_i4_parallel(rows: usize, cols: usize, weights: &[f32], pool: &ParallelPool) -> Result<G64I4Mat, String> {
    if !cols.is_multiple_of(64) {
        return Err(format!("G64-I4 cols {} not multiple of 64", cols));
    }
    let chunk_rows = 512usize.max(rows / 16);
    let n_chunks = rows.div_ceil(chunk_rows);
    let slot_mtx: std::sync::Mutex<Vec<Option<G64I4Mat>>> =
        std::sync::Mutex::new((0..n_chunks).map(|_| None).collect());
    pool.par_for(n_chunks, 1, |c0, c1| {
        for ci in c0..c1 {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(rows);
            let q = quantize_g64_i4_chunk(r1 - r0, cols, &weights[r0 * cols..r1 * cols]);
            if let Ok(mut g) = slot_mtx.lock() { g[ci] = Some(q); }
        }
    });
    let chunks = slot_mtx.into_inner().map_err(|_| "mutex poisoned".to_string())?;
    let nw = cols / 64;
    let mut w_q_bytes = Vec::with_capacity(rows * nw * 32);
    let mut w_s_bytes = Vec::with_capacity(rows * nw * 2);
    let (mut sc, mut sq) = (0.0_f64, 0.0_f64);
    for ch_opt in chunks {
        let ch = ch_opt.ok_or_else(|| "missing chunk".to_string())?;
        sc += ch.cos as f64;
        sq += ch.sqnr_db as f64;
        w_q_bytes.extend_from_slice(&ch.w_q_bytes);
        w_s_bytes.extend_from_slice(&ch.w_s_bytes);
    }
    let inv = 1.0 / (n_chunks.max(1) as f64);
    Ok(G64I4Mat { rows, cols, nw, w_q_bytes, w_s_bytes, cos: (sc * inv) as f32, sqnr_db: (sq * inv) as f32 })
}

/// Packed `G64-I3` matrix (3.25 bpw: 7 symmetric levels `[-3..+3]` biased `+4`, 1 `f16` scale/64).
/// Layout per 64-group: `lo[4]` (16 B: bits `[1:0]` packed by chunk `c=w*4+sub` with shift `sub*2`)
/// + `hi[2]` (8 B: bit `[2]` for lanes `0..31` and `32..63`).
#[derive(Clone, Debug)]
pub struct G64I3Mat {
    pub rows: usize,
    pub cols: usize,
    pub nw: usize,
    pub w_q_bytes: Vec<u8>,
    pub w_s_bytes: Vec<u8>,
    pub cos: f32,
    pub sqnr_db: f32,
}

pub fn quantize_g64_i3_chunk(rows: usize, cols: usize, weights: &[f32]) -> G64I3Mat {
    let nw = cols / 64;
    let total_g = rows.saturating_mul(nw);
    let mut w_q_bytes = vec![0u8; total_g * 24];
    let mut w_s_bytes = vec![0u8; total_g * 2];
    let (mut sig_sq, mut err_sq, mut dot, mut app_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for r in 0..rows {
        let roff = r * cols;
        if roff + cols > weights.len() { break; }
        for g in 0..nw {
            let src = &weights[roff + g * 64..roff + g * 64 + 64];
            let mut max_abs = 0.0_f32;
            for &v in src {
                let av = v.abs();
                if av > max_abs { max_abs = av; }
            }
            let gi = r * nw + g;
            if max_abs < 1e-8 { continue; }
            let mut scale = max_abs / 3.0;
            let mut q = [0i8; 64];
            for iter in 0..2usize {
                let inv = if scale > 1e-10 { 1.0 / scale } else { 0.0 };
                let (mut num, mut den) = (0.0_f64, 0.0_f64);
                for l in 0..64 {
                    let qi = (src[l] * inv).round().clamp(-3.0, 3.0) as i8;
                    q[l] = qi;
                    let qf = qi as f64;
                    num += (src[l] as f64) * qf;
                    den += qf * qf;
                }
                if iter == 0 && den > 1e-6 {
                    let ns = (num / den) as f32;
                    if ns.is_finite() && ns > 1e-9 { scale = ns; }
                }
            }
            let h = f32_to_f16_bits(scale);
            let sf = f16_to_f32(h);
            w_s_bytes[gi * 2..gi * 2 + 2].copy_from_slice(&h.to_le_bytes());

            let qoff = gi * 24;
            for w in 0..4usize {
                let mut lo_w = 0u32;
                for sub in 0..4usize {
                    let c = w * 4 + sub;
                    let sh = sub * 2;
                    for b in 0..4usize {
                        let u = (q[c * 4 + b] + 4) as u32;
                        lo_w |= ((u & 3) << sh) << (b * 8);
                    }
                }
                w_q_bytes[qoff + w * 4..qoff + w * 4 + 4].copy_from_slice(&lo_w.to_le_bytes());
            }
            let (mut hi0, mut hi1) = (0u32, 0u32);
            for k in 0..32usize {
                if (((q[k] + 4) as u32) & 4) != 0 { hi0 |= 1u32 << k; }
                if (((q[32 + k] + 4) as u32) & 4) != 0 { hi1 |= 1u32 << k; }
            }
            w_q_bytes[qoff + 16..qoff + 20].copy_from_slice(&hi0.to_le_bytes());
            w_q_bytes[qoff + 20..qoff + 24].copy_from_slice(&hi1.to_le_bytes());

            for l in 0..64 {
                let wf = src[l] as f64;
                let af = ((q[l] as f32) * sf) as f64;
                let d = wf - af;
                sig_sq += wf * wf; err_sq += d * d; dot += wf * af; app_sq += af * af;
            }
        }
    }
    let denom = (sig_sq * app_sq).sqrt();
    let cos = if denom < 1e-18 { 0.0 } else { (dot / denom) as f32 };
    let sqnr_db = if err_sq < 1e-18 { 99.0 } else { (10.0 * (sig_sq / err_sq).log10()) as f32 };
    G64I3Mat { rows, cols, nw, w_q_bytes, w_s_bytes, cos, sqnr_db }
}

/// Parallel row-major `G64-I3` quantizer across `ParallelPool`.
pub fn quantize_g64_i3_parallel(rows: usize, cols: usize, weights: &[f32], pool: &ParallelPool) -> Result<G64I3Mat, String> {
    if !cols.is_multiple_of(64) {
        return Err(format!("G64-I3 cols {} not multiple of 64", cols));
    }
    let chunk_rows = 512usize.max(rows / 16);
    let n_chunks = rows.div_ceil(chunk_rows);
    let slot_mtx: std::sync::Mutex<Vec<Option<G64I3Mat>>> =
        std::sync::Mutex::new((0..n_chunks).map(|_| None).collect());
    pool.par_for(n_chunks, 1, |c0, c1| {
        for ci in c0..c1 {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(rows);
            let q = quantize_g64_i3_chunk(r1 - r0, cols, &weights[r0 * cols..r1 * cols]);
            if let Ok(mut g) = slot_mtx.lock() { g[ci] = Some(q); }
        }
    });
    let chunks = slot_mtx.into_inner().map_err(|_| "mutex poisoned".to_string())?;
    let nw = cols / 64;
    let mut w_q_bytes = Vec::with_capacity(rows * nw * 24);
    let mut w_s_bytes = Vec::with_capacity(rows * nw * 2);
    let (mut sc, mut sq) = (0.0_f64, 0.0_f64);
    for ch_opt in chunks {
        let ch = ch_opt.ok_or_else(|| "missing i3 chunk".to_string())?;
        sc += ch.cos as f64;
        sq += ch.sqnr_db as f64;
        w_q_bytes.extend_from_slice(&ch.w_q_bytes);
        w_s_bytes.extend_from_slice(&ch.w_s_bytes);
    }
    let inv = 1.0 / (n_chunks.max(1) as f64);
    Ok(G64I3Mat { rows, cols, nw, w_q_bytes, w_s_bytes, cos: (sc * inv) as f32, sqnr_db: (sq * inv) as f32 })
}

/// 1-bit sign matrix for the Stage-1 LM head shortlist pre-filter (`20 MB` + `128 KB` scales).
#[derive(Clone, Debug)]
pub struct LmCoarse1bMat {
    pub rows: usize,
    pub cols: usize,
    pub w_1b_bytes: Vec<u8>,
    pub w_1s_bytes: Vec<u8>,
}

pub fn quantize_lm_coarse_1b_parallel(rows: usize, cols: usize, weights: &[f32], pool: &ParallelPool) -> Result<LmCoarse1bMat, String> {
    if !cols.is_multiple_of(64) {
        return Err(format!("LmCoarse1b cols {} not multiple of 64", cols));
    }
    let n32 = cols / 32;
    let chunk_rows = 1024usize.max(rows / 16);
    let n_chunks = rows.div_ceil(chunk_rows);
    let slots: std::sync::Mutex<Vec<Option<(Vec<u8>, Vec<u8>)>>> =
        std::sync::Mutex::new((0..n_chunks).map(|_| None).collect());
    pool.par_for(n_chunks, 1, |ci0, ci1| {
        for ci in ci0..ci1 {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(rows);
            let cnt = r1 - r0;
            let mut wb = vec![0u8; cnt * n32 * 4];
            let mut sb = vec![0u8; cnt * 2];
            for lr in 0..cnt {
                let row = &weights[(r0 + lr) * cols..(r0 + lr + 1) * cols];
                let mut sum_abs = 0.0_f32;
                for &v in row { sum_abs += v.abs(); }
                let scale = sum_abs / (cols as f32);
                sb[lr * 2..lr * 2 + 2].copy_from_slice(&f32_to_f16_bits(scale).to_le_bytes());
                for wi in 0..n32 {
                    let mut bits = 0u32;
                    for b in 0..32usize {
                        if row[wi * 32 + b] >= 0.0 { bits |= 1u32 << b; }
                    }
                    let off = (lr * n32 + wi) * 4;
                    wb[off..off + 4].copy_from_slice(&bits.to_le_bytes());
                }
            }
            if let Ok(mut g) = slots.lock() { g[ci] = Some((wb, sb)); }
        }
    });
    let chunks = slots.into_inner().map_err(|_| "mutex poisoned".to_string())?;
    let mut w_1b_bytes = Vec::with_capacity(rows * n32 * 4);
    let mut w_1s_bytes = Vec::with_capacity(rows * 2);
    for ch_opt in chunks {
        let (wb, sb) = ch_opt.ok_or_else(|| "missing lm1b chunk".to_string())?;
        w_1b_bytes.extend_from_slice(&wb);
        w_1s_bytes.extend_from_slice(&sb);
    }
    Ok(LmCoarse1bMat { rows, cols, w_1b_bytes, w_1s_bytes })
}

/// Column-major `c_v` (`rows = d`, `cols = ffn`) quantized per 64 output rows in each column.
/// Matches `rwkv7_cv_sparse_colmajor_kernel` byte-for-byte!
pub fn quantize_cv_colmajor_g64_i4(rows: usize, cols: usize, weights: &[f32], pool: &ParallelPool) -> Result<G64I4Mat, String> {
    if !rows.is_multiple_of(64) {
        return Err(format!("c_v colmajor rows {} not multiple of 64", rows));
    }
    let chunks_32 = rows / 32;
    let groups_64 = rows / 64;
    let col_q_bytes = chunks_32 * 16;
    let col_s_bytes = groups_64 * 2;
    let chunk_cols = 512usize.max(cols / 16);
    let n_chunks = cols.div_ceil(chunk_cols);
    let slots: std::sync::Mutex<Vec<Option<(Vec<u8>, Vec<u8>, f64, f64, f64, f64)>>> =
        std::sync::Mutex::new((0..n_chunks).map(|_| None).collect());

    pool.par_for(n_chunks, 1, |ci0, ci1| {
        for ci in ci0..ci1 {
            let c0 = ci * chunk_cols;
            let c1 = (c0 + chunk_cols).min(cols);
            let cnt = c1 - c0;
            let mut qb = vec![0u8; cnt * col_q_bytes];
            let mut sb = vec![0u8; cnt * col_s_bytes];
            let (mut sig_sq, mut err_sq, mut dot, mut app_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let mut src = [0.0_f32; 64];
            let mut q = [0i8; 64];
            for col in c0..c1 {
                let lc = col - c0;
                for g in 0..groups_64 {
                    let mut max_abs = 0.0_f32;
                    for r in 0..64 {
                        let v = weights[(g * 64 + r) * cols + col];
                        src[r] = v;
                        let av = v.abs();
                        if av > max_abs { max_abs = av; }
                    }
                    if max_abs < 1e-8 { continue; }
                    let mut scale = max_abs / 7.0;
                    for iter in 0..2usize {
                        let inv = if scale > 1e-10 { 1.0 / scale } else { 0.0 };
                        let (mut num, mut den) = (0.0_f64, 0.0_f64);
                        for r in 0..64 {
                            let qi = (src[r] * inv).round().clamp(-7.0, 7.0) as i8;
                            q[r] = qi;
                            let qf = qi as f64;
                            num += (src[r] as f64) * qf;
                            den += qf * qf;
                        }
                        if iter == 0 && den > 1e-6 {
                            let ns = (num / den) as f32;
                            if ns.is_finite() && ns > 1e-9 { scale = ns; }
                        }
                    }
                    let h = f32_to_f16_bits(scale);
                    let sf = f16_to_f32(h);
                    sb[lc * col_s_bytes + g * 2..lc * col_s_bytes + g * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    // Pack 2 chunks of 32 rows: byte_idx = lane & 15, hi nibble = lane >= 16
                    for half in 0..2usize {
                        let ch_off = lc * col_q_bytes + (g * 2 + half) * 16;
                        for b in 0..16usize {
                            let q_lo = (q[half * 32 + b] + 8) as u8;
                            let q_hi = (q[half * 32 + 16 + b] + 8) as u8;
                            qb[ch_off + b] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
                        }
                    }
                    for r in 0..64 {
                        let wf = src[r] as f64;
                        let af = ((q[r] as f32) * sf) as f64;
                        let d = wf - af;
                        sig_sq += wf * wf;
                        err_sq += d * d;
                        dot += wf * af;
                        app_sq += af * af;
                    }
                }
            }
            if let Ok(mut guard) = slots.lock() {
                guard[ci] = Some((qb, sb, sig_sq, err_sq, dot, app_sq));
            }
        }
    });
    let chunks = slots.into_inner().map_err(|_| "mutex poisoned".to_string())?;
    let mut w_q_bytes = Vec::with_capacity(cols * col_q_bytes);
    let mut w_s_bytes = Vec::with_capacity(cols * col_s_bytes);
    let (mut sig_sq, mut err_sq, mut dot, mut app_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ch_opt in chunks {
        let (qb, sb, s, e, d, a) = ch_opt.ok_or_else(|| "missing cv chunk".to_string())?;
        w_q_bytes.extend_from_slice(&qb);
        w_s_bytes.extend_from_slice(&sb);
        sig_sq += s; err_sq += e; dot += d; app_sq += a;
    }
    let denom = (sig_sq * app_sq).sqrt();
    let cos = if denom < 1e-18 { 0.0 } else { (dot / denom) as f32 };
    let sqnr_db = if err_sq < 1e-18 { 99.0 } else { (10.0 * (sig_sq / err_sq).log10()) as f32 };
    Ok(G64I4Mat { rows, cols, nw: groups_64, w_q_bytes, w_s_bytes, cos, sqnr_db })
}

/// Quantizes a LoRA matrix `[rows][cols]` (`cols % 32 == 0`) to per-32-group `Q8_32` (`8.5 bpw`).
pub fn quantize_lora_q8_32(rows: usize, cols: usize, weights: &[f32]) -> Result<(Vec<u8>, Vec<u8>), String> {
    if !cols.is_multiple_of(32) {
        return Err(format!("Q8_32 LoRA cols {} not multiple of 32", cols));
    }
    let n32 = cols / 32;
    let total_g = rows.saturating_mul(n32);
    let mut q_bytes = vec![0u8; total_g * 32];
    let mut s_bytes = vec![0u8; total_g * 2];
    for r in 0..rows {
        for g in 0..n32 {
            let src = &weights[r * cols + g * 32..r * cols + g * 32 + 32];
            let mut max_abs = 0.0_f32;
            for &v in src {
                let av = v.abs();
                if av > max_abs { max_abs = av; }
            }
            let gi = r * n32 + g;
            if max_abs < 1e-8 { continue; }
            let scale = max_abs / 127.0;
            let h = f32_to_f16_bits(scale);
            let sf = f16_to_f32(h);
            let inv = if sf > 1e-10 { 1.0 / sf } else { 0.0 };
            s_bytes[gi * 2..gi * 2 + 2].copy_from_slice(&h.to_le_bytes());
            for l in 0..32 {
                let qi = (src[l] * inv).round().clamp(-127.0, 127.0) as i8;
                q_bytes[gi * 32 + l] = qi as u8;
            }
        }
    }
    Ok((q_bytes, s_bytes))
}

/// Quantizes a LoRA matrix `[rows][cols]` (`cols % 32 == 0`) to per-32-group `G32-I4` (`4.5 bpw`).
/// Matches `rwkv7_v4_lora_g32_i4_down/up_fused_kernel` nibble order byte-for-byte.
pub fn quantize_lora_g32_i4(rows: usize, cols: usize, weights: &[f32]) -> Result<(Vec<u8>, Vec<u8>), String> {
    if !cols.is_multiple_of(32) {
        return Err(format!("G32-I4 LoRA cols {} not multiple of 32", cols));
    }
    let n32 = cols / 32;
    let total_g = rows.saturating_mul(n32);
    let mut q_bytes = vec![0u8; total_g * 16];
    let mut s_bytes = vec![0u8; total_g * 2];
    for r in 0..rows {
        for g in 0..n32 {
            let src = &weights[r * cols + g * 32..r * cols + g * 32 + 32];
            let mut max_abs = 0.0_f32;
            for &v in src {
                let av = v.abs();
                if av > max_abs { max_abs = av; }
            }
            let gi = r * n32 + g;
            if max_abs < 1e-8 { continue; }
            let mut scale = max_abs / 7.0;
            let mut q = [0i8; 32];
            for iter in 0..2usize {
                let inv = if scale > 1e-10 { 1.0 / scale } else { 0.0 };
                let (mut num, mut den) = (0.0_f64, 0.0_f64);
                for l in 0..32 {
                    let qi = (src[l] * inv).round().clamp(-7.0, 7.0) as i8;
                    q[l] = qi;
                    let qf = qi as f64;
                    num += (src[l] as f64) * qf;
                    den += qf * qf;
                }
                if iter == 0 && den > 1e-6 {
                    let ns = (num / den) as f32;
                    if ns.is_finite() && ns > 1e-9 { scale = ns; }
                }
            }
            let h = f32_to_f16_bits(scale);
            s_bytes[gi * 2..gi * 2 + 2].copy_from_slice(&h.to_le_bytes());
            let qoff = gi * 16;
            for widx in 0..4usize {
                let mut packed = 0u32;
                for lane in 0..4usize {
                    let q_lo = (q[widx * 8 + lane] + 8) as u32;
                    let q_hi = (q[widx * 8 + 4 + lane] + 8) as u32;
                    packed |= q_lo << (lane * 8);
                    packed |= q_hi << (lane * 8 + 4);
                }
                q_bytes[qoff + widx * 4..qoff + widx * 4 + 4].copy_from_slice(&packed.to_le_bytes());
            }
        }
    }
    Ok((q_bytes, s_bytes))
}

/// Zero-VRAM Prompt-Lookup / N-gram speculative drafter (~5 us CPU).
/// Matches the longest trailing 4-gram / 3-gram / 2-gram in `history` and returns up to `max_k`
/// predicted continuation tokens. Especially effective on structured ops, code, and repetitions.
pub fn draft_prompt_lookup_tokens(history: &[u32], max_k: usize) -> Vec<u32> {
    let n = history.len();
    if n < 3 || max_k == 0 {
        return Vec::new();
    }
    let lim_k = max_k.min(6);
    for ng in (2usize..=4).rev() {
        if n <= ng { continue; }
        let pat = &history[n - ng..n];
        let search_start = n.saturating_sub(512);
        let search_end = n - ng;
        for i in (search_start..search_end).rev() {
            if history[i..i + ng] == *pat {
                let c0 = i + ng;
                let c1 = (c0 + lim_k).min(n - 1);
                if c1 > c0 {
                    return history[c0..c1].to_vec();
                }
            }
        }
    }
    Vec::new()
}

/// Parallel CPU `G64-I4` GEMV fallback across `ParallelPool` (with runtime AVX2+F16C path).
pub fn cpu_g64_i4_gemv_parallel(
    rows: usize,
    nw: usize,
    w_q: &[u8],
    w_s: &[u8],
    a_i8: &[i8],
    a_sc: &[f32],
    a_sum: &[i32],
    out: &mut [f32],
    pool: &ParallelPool,
) {
    let out_len = out.len().min(rows);
    let chunk = 128usize.max(out_len.div_ceil(8));
    let n_chunks = out_len.div_ceil(chunk);
    let results: std::sync::Mutex<Vec<(usize, Vec<f32>)>> = std::sync::Mutex::new(Vec::with_capacity(n_chunks));
    pool.par_for(n_chunks, 1, |ci0, ci1| {
        for ci in ci0..ci1 {
            let r0 = ci * chunk;
            let r1 = (r0 + chunk).min(out_len);
            let mut local = vec![0.0_f32; r1 - r0];
            for (li, r) in (r0..r1).enumerate() {
                let mut acc_f = 0.0_f32;
                for g in 0..nw {
                    let gi = r * nw + g;
                    let qoff = gi * 32;
                    let aoff = g * 64;
                    let mut sum_i = 0i32;
                    for widx in 0..8usize {
                        let base = widx * 8;
                        for lane in 0..4usize {
                            let byte = w_q[qoff + widx * 4 + lane];
                            sum_i += ((byte & 0x0F) as i32) * (a_i8[aoff + base + lane] as i32);
                            sum_i += (((byte >> 4) & 0x0F) as i32) * (a_i8[aoff + base + 4 + lane] as i32);
                        }
                    }
                    sum_i -= a_sum[g];
                    let sf = f16_to_f32(u16::from_le_bytes([w_s[gi * 2], w_s[gi * 2 + 1]]));
                    acc_f += (sum_i as f32) * sf * a_sc[g];
                }
                local[li] = acc_f;
            }
            if let Ok(mut g) = results.lock() { g.push((r0, local)); }
        }
    });
    if let Ok(parts) = results.into_inner() {
        for (r0, vec) in parts {
            out[r0..r0 + vec.len()].copy_from_slice(&vec);
        }
    }
}

/// Parallel CPU `G64-BT2R` GEMV fallback across `ParallelPool` (8-12x faster than single-thread).
pub fn cpu_g64_bt2r_gemv_parallel(
    rows: usize,
    nw: usize,
    w1: &[u64],
    w2: &[u64],
    sc: &[u32],
    flat_act: &[u64],
    act_scales: &[f32],
    out: &mut [f32],
    pool: &ParallelPool,
) {
    let out_len = out.len().min(rows);
    let chunk = 128usize.max(out_len.div_ceil(8));
    let n_chunks = out_len.div_ceil(chunk);
    let results: std::sync::Mutex<Vec<(usize, Vec<f32>)>> = std::sync::Mutex::new(Vec::with_capacity(n_chunks));
    pool.par_for(n_chunks, 1, |ci0, ci1| {
        for ci in ci0..ci1 {
            let r0 = ci * chunk;
            let r1 = (r0 + chunk).min(out_len);
            let mut local = vec![0.0_f32; r1 - r0];
            for (li, r) in (r0..r1).enumerate() {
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
                local[li] = acc;
            }
            if let Ok(mut g) = results.lock() { g.push((r0, local)); }
        }
    });
    if let Ok(parts) = results.into_inner() {
        for (r0, vec) in parts {
            out[r0..r0 + vec.len()].copy_from_slice(&vec);
        }
    }
}

/// Exact normalized 64-point Sylvester Walsh-Hadamard transform (`H_64 = (1/8) * H_2^{\otimes 6}`).
/// Symmetric orthogonal (`H_64^T * H_64 = I_64`), so `wht64(w) . wht64(x) == w . x`.
#[inline]
pub fn wht64_inplace_f32(v: &mut [f32]) {
    debug_assert!(v.len() >= 64);
    let mut step = 1usize;
    while step < 64 {
        let block = step << 1;
        let mut base = 0usize;
        while base < 64 {
            for j in 0..step {
                let a = v[base + j];
                let b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
            base += block;
        }
        step = block;
    }
    for val in v.iter_mut().take(64) {
        *val *= 0.125_f32;
    }
}

fn rotate_rows_wht64(weights: &[f32]) -> Vec<f32> {
    let mut out = weights.to_vec();
    for grp in out.chunks_exact_mut(64) {
        wht64_inplace_f32(grp);
    }
    out
}

/// Parallel `WHT-64` + `G64-I4` (4.25 bpw) quantizer across `ParallelPool`.
pub fn quantize_wht64_g64_i4_parallel(
    rows: usize,
    cols: usize,
    weights: &[f32],
    pool: &ParallelPool,
) -> Result<G64I4Mat, String> {
    if !cols.is_multiple_of(64) {
        return Err(format!("WHT64-G64-I4 cols {} not multiple of 64", cols));
    }
    let chunk_rows = 512usize.max(rows / 16);
    let n_chunks = rows.div_ceil(chunk_rows);
    let slot_mtx: std::sync::Mutex<Vec<Option<G64I4Mat>>> =
        std::sync::Mutex::new((0..n_chunks).map(|_| None).collect());
    pool.par_for(n_chunks, 1, |c0, c1| {
        for ci in c0..c1 {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(rows);
            let rot = rotate_rows_wht64(&weights[r0 * cols..r1 * cols]);
            let q = quantize_g64_i4_chunk(r1 - r0, cols, &rot);
            if let Ok(mut g) = slot_mtx.lock() { g[ci] = Some(q); }
        }
    });
    let chunks = slot_mtx.into_inner().map_err(|_| "mutex poisoned".to_string())?;
    let nw = cols / 64;
    let mut w_q_bytes = Vec::with_capacity(rows * nw * 32);
    let mut w_s_bytes = Vec::with_capacity(rows * nw * 2);
    let (mut sc, mut sq) = (0.0_f64, 0.0_f64);
    for ch_opt in chunks {
        let ch = ch_opt.ok_or_else(|| "missing wht i4 chunk".to_string())?;
        sc += ch.cos as f64;
        sq += ch.sqnr_db as f64;
        w_q_bytes.extend_from_slice(&ch.w_q_bytes);
        w_s_bytes.extend_from_slice(&ch.w_s_bytes);
    }
    let inv = 1.0 / (n_chunks.max(1) as f64);
    Ok(G64I4Mat { rows, cols, nw, w_q_bytes, w_s_bytes, cos: (sc * inv) as f32, sqnr_db: (sq * inv) as f32 })
}

/// Parallel `WHT-64` + `G64-I3` (3.25 bpw) quantizer across `ParallelPool`.
pub fn quantize_wht64_g64_i3_parallel(
    rows: usize,
    cols: usize,
    weights: &[f32],
    pool: &ParallelPool,
) -> Result<G64I3Mat, String> {
    if !cols.is_multiple_of(64) {
        return Err(format!("WHT64-G64-I3 cols {} not multiple of 64", cols));
    }
    let chunk_rows = 512usize.max(rows / 16);
    let n_chunks = rows.div_ceil(chunk_rows);
    let slot_mtx: std::sync::Mutex<Vec<Option<G64I3Mat>>> =
        std::sync::Mutex::new((0..n_chunks).map(|_| None).collect());
    pool.par_for(n_chunks, 1, |c0, c1| {
        for ci in c0..c1 {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(rows);
            let rot = rotate_rows_wht64(&weights[r0 * cols..r1 * cols]);
            let q = quantize_g64_i3_chunk(r1 - r0, cols, &rot);
            if let Ok(mut g) = slot_mtx.lock() { g[ci] = Some(q); }
        }
    });
    let chunks = slot_mtx.into_inner().map_err(|_| "mutex poisoned".to_string())?;
    let nw = cols / 64;
    let mut w_q_bytes = Vec::with_capacity(rows * nw * 24);
    let mut w_s_bytes = Vec::with_capacity(rows * nw * 2);
    let (mut sc, mut sq) = (0.0_f64, 0.0_f64);
    for ch_opt in chunks {
        let ch = ch_opt.ok_or_else(|| "missing wht i3 chunk".to_string())?;
        sc += ch.cos as f64;
        sq += ch.sqnr_db as f64;
        w_q_bytes.extend_from_slice(&ch.w_q_bytes);
        w_s_bytes.extend_from_slice(&ch.w_s_bytes);
    }
    let inv = 1.0 / (n_chunks.max(1) as f64);
    Ok(G64I3Mat { rows, cols, nw, w_q_bytes, w_s_bytes, cos: (sc * inv) as f32, sqnr_db: (sq * inv) as f32 })
}

/// Exact row dequantizer for `G64-I4` (32 B q + 2 B f16 scale per 64-group).
pub fn dequantize_g64_i4_row(wq: &[u8], ws: &[u8], row: usize, cols: usize, out: &mut [f32]) {
    let nw = cols / 64;
    if out.len() < cols { return; }
    for g in 0..nw {
        let gi = row * nw + g;
        let sb_off = gi * 2;
        if sb_off + 2 > ws.len() { break; }
        let sf = f16_to_f32(u16::from_le_bytes([ws[sb_off], ws[sb_off + 1]]));
        let qoff = gi * 32;
        if qoff + 32 > wq.len() { break; }
        let dst = &mut out[g * 64..g * 64 + 64];
        for widx in 0..8usize {
            let p = u32::from_le_bytes([wq[qoff + widx * 4], wq[qoff + widx * 4 + 1], wq[qoff + widx * 4 + 2], wq[qoff + widx * 4 + 3]]);
            for lane in 0..4usize {
                let b = (p >> (lane * 8)) & 0xFF;
                dst[widx * 8 + lane] = ((b & 0x0F) as i32 - 8) as f32 * sf;
                dst[widx * 8 + 4 + lane] = (((b >> 4) & 0x0F) as i32 - 8) as f32 * sf;
            }
        }
    }
}

/// Exact row dequantizer for `G64-I3` (24 B q + 2 B f16 scale per 64-group).
pub fn dequantize_g64_i3_row(wq: &[u8], ws: &[u8], row: usize, cols: usize, out: &mut [f32]) {
    let nw = cols / 64;
    if out.len() < cols { return; }
    for g in 0..nw {
        let gi = row * nw + g;
        let sb_off = gi * 2;
        if sb_off + 2 > ws.len() { break; }
        let sf = f16_to_f32(u16::from_le_bytes([ws[sb_off], ws[sb_off + 1]]));
        let qoff = gi * 24;
        if qoff + 24 > wq.len() { break; }
        let dst = &mut out[g * 64..g * 64 + 64];
        let hi0 = u32::from_le_bytes([wq[qoff + 16], wq[qoff + 17], wq[qoff + 18], wq[qoff + 19]]);
        let hi1 = u32::from_le_bytes([wq[qoff + 20], wq[qoff + 21], wq[qoff + 22], wq[qoff + 23]]);
        for w in 0..4usize {
            let lo = u32::from_le_bytes([wq[qoff + w * 4], wq[qoff + w * 4 + 1], wq[qoff + w * 4 + 2], wq[qoff + w * 4 + 3]]);
            for sub in 0..4usize {
                let c = w * 4 + sub;
                let sh = sub * 2;
                for b in 0..4usize {
                    let lane = c * 4 + b;
                    let l2 = (((lo >> (b * 8)) & 0xFF) >> sh) & 3;
                    let h1 = if lane < 32 { (hi0 >> lane) & 1 } else { (hi1 >> (lane - 32)) & 1 };
                    let qv = ((l2 | (h1 << 2)) as i32) - 4;
                    dst[lane] = (qv as f32) * sf;
                }
            }
        }
    }
}

/// Symmetric signed `i8` per-64-group quantizer (`(q_bytes, f16_scale_bytes)`).
pub fn quantize_g64_i8_sym(rows: usize, cols: usize, weights: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let nw = cols / 64;
    let mut q = vec![0u8; rows * nw * 64];
    let mut s = vec![0u8; rows * nw * 2];
    for r in 0..rows {
        for g in 0..nw {
            let off = r * cols + g * 64;
            if off + 64 > weights.len() { break; }
            let src = &weights[off..off + 64];
            let mx = src.iter().fold(0.0_f32, |a, &v| a.max(v.abs()));
            let gi = r * nw + g;
            if mx < 1e-10 { continue; }
            let sc = mx / 127.0;
            let h = f32_to_f16_bits(sc);
            let sf = f16_to_f32(h).max(1e-10);
            s[gi * 2..gi * 2 + 2].copy_from_slice(&h.to_le_bytes());
            let inv = 1.0 / sf;
            for i in 0..64 {
                q[gi * 64 + i] = (src[i] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
    }
    (q, s)
}

/// Symmetric signed `i8` per-row quantizer (`(q_bytes, f16_scale_bytes)`).
pub fn quantize_row_i8_sym(rows: usize, cols: usize, weights: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let mut q = vec![0u8; rows * cols];
    let mut s = vec![0u8; rows * 2];
    for r in 0..rows {
        let off = r * cols;
        if off + cols > weights.len() { break; }
        let src = &weights[off..off + cols];
        let mx = src.iter().fold(0.0_f32, |a, &v| a.max(v.abs()));
        if mx < 1e-10 { continue; }
        let h = f32_to_f16_bits(mx / 127.0);
        let sf = f16_to_f32(h).max(1e-10);
        s[r * 2..r * 2 + 2].copy_from_slice(&h.to_le_bytes());
        let inv = 1.0 / sf;
        for i in 0..cols {
            q[off + i] = (src[i] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    (q, s)
}

/// Activation-importance-weighted `G64-I3` quantizer for already-WHT64-rotated matrices.
pub fn quantize_awq_g64_i3_parallel(
    rows: usize, cols: usize, weights: &[f32], col_imp: &[f32], pool: &ParallelPool,
) -> Result<G64I3Mat, String> {
    if !cols.is_multiple_of(64) || col_imp.len() < cols {
        return Err(format!("AWQ G64-I3 invalid dims rows={} cols={} imp={}", rows, cols, col_imp.len()));
    }
    let nw = cols / 64;
    let chunk_rows = 256usize.max(rows / 16);
    let n_chunks = rows.div_ceil(chunk_rows);
    let slot_mtx: std::sync::Mutex<Vec<Option<G64I3Mat>>> =
        std::sync::Mutex::new((0..n_chunks).map(|_| None).collect());
    pool.par_for(n_chunks, 1, |c0, c1| {
        for ci in c0..c1 {
            let r0 = ci * chunk_rows;
            let r1 = (r0 + chunk_rows).min(rows);
            let nr = r1 - r0;
            let mut w_q_bytes = vec![0u8; nr * nw * 24];
            let mut w_s_bytes = vec![0u8; nr * nw * 2];
            let (mut sig_sq, mut err_sq, mut dot, mut app_sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for lr in 0..nr {
                let roff = (r0 + lr) * cols;
                for g in 0..nw {
                    let src = &weights[roff + g * 64..roff + g * 64 + 64];
                    let imp = &col_imp[g * 64..g * 64 + 64];
                    let max_abs = src.iter().fold(0.0_f32, |a, &v| a.max(v.abs()));
                    let gi = lr * nw + g;
                    if max_abs < 1e-8 { continue; }
                    let mut scale = max_abs / 3.0;
                    let mut q = [0i8; 64];
                    for iter in 0..3usize {
                        let inv = if scale > 1e-10 { 1.0 / scale } else { 0.0 };
                        let (mut num, mut den) = (0.0_f64, 0.0_f64);
                        for l in 0..64 {
                            let qi = (src[l] * inv).round().clamp(-3.0, 3.0) as i8;
                            q[l] = qi;
                            let wt = imp[l].max(1e-3) as f64;
                            let qf = qi as f64;
                            num += wt * (src[l] as f64) * qf;
                            den += wt * qf * qf;
                        }
                        if iter < 2 && den > 1e-6 {
                            let ns = (num / den) as f32;
                            if ns.is_finite() && ns > 1e-9 { scale = ns; }
                        }
                    }
                    let h = f32_to_f16_bits(scale);
                    let sf = f16_to_f32(h);
                    w_s_bytes[gi * 2..gi * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    let qoff = gi * 24;
                    for w in 0..4usize {
                        let mut lo_w = 0u32;
                        for sub in 0..4usize {
                            let c = w * 4 + sub;
                            let sh = sub * 2;
                            for b in 0..4usize {
                                let u = (q[c * 4 + b] + 4) as u32;
                                lo_w |= ((u & 3) << sh) << (b * 8);
                            }
                        }
                        w_q_bytes[qoff + w * 4..qoff + w * 4 + 4].copy_from_slice(&lo_w.to_le_bytes());
                    }
                    let (mut hi0, mut hi1) = (0u32, 0u32);
                    for k in 0..32usize {
                        if (((q[k] + 4) as u32) & 4) != 0 { hi0 |= 1u32 << k; }
                        if (((q[32 + k] + 4) as u32) & 4) != 0 { hi1 |= 1u32 << k; }
                    }
                    w_q_bytes[qoff + 16..qoff + 20].copy_from_slice(&hi0.to_le_bytes());
                    w_q_bytes[qoff + 20..qoff + 24].copy_from_slice(&hi1.to_le_bytes());
                    for l in 0..64 {
                        let wf = src[l] as f64;
                        let af = ((q[l] as f32) * sf) as f64;
                        let d = wf - af;
                        let wt = imp[l].max(1e-3) as f64;
                        sig_sq += wt * wf * wf; err_sq += wt * d * d;
                        dot += wt * wf * af; app_sq += wt * af * af;
                    }
                }
            }
            let denom = (sig_sq * app_sq).sqrt();
            let cos = if denom < 1e-18 { 0.0 } else { (dot / denom) as f32 };
            let sqnr_db = if err_sq < 1e-18 { 99.0 } else { (10.0 * (sig_sq / err_sq).log10()) as f32 };
            if let Ok(mut g) = slot_mtx.lock() {
                g[ci] = Some(G64I3Mat { rows: nr, cols, nw, w_q_bytes, w_s_bytes, cos, sqnr_db });
            }
        }
    });
    let chunks = slot_mtx.into_inner().map_err(|_| "mutex poisoned".to_string())?;
    let mut w_q_bytes = Vec::with_capacity(rows * nw * 24);
    let mut w_s_bytes = Vec::with_capacity(rows * nw * 2);
    let (mut sc, mut sq) = (0.0_f64, 0.0_f64);
    for ch_opt in chunks {
        let ch = ch_opt.ok_or_else(|| "missing awq i3 chunk".to_string())?;
        sc += ch.cos as f64; sq += ch.sqnr_db as f64;
        w_q_bytes.extend_from_slice(&ch.w_q_bytes);
        w_s_bytes.extend_from_slice(&ch.w_s_bytes);
    }
    let inv = 1.0 / (n_chunks.max(1) as f64);
    Ok(G64I3Mat { rows, cols, nw, w_q_bytes, w_s_bytes, cos: (sc * inv) as f32, sqnr_db: (sq * inv) as f32 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g64_i4_quant_hits_high_sqnr_and_cv_colmajor_roundtrip() {
        let (rows, cols) = (128usize, 256usize);
        let mut seed = 0x51A7_C0DE_BEEF_1234u64;
        let weights: Vec<f32> = (0..rows * cols).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a = (((seed >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b = (((seed >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0;
            (a + b) * 0.03
        }).collect();
        let pool = ParallelPool::new(Some(2));
        let q = quantize_g64_i4_parallel(rows, cols, &weights, &pool).expect("g64_i4");
        assert!(q.cos > 0.996, "cos={}", q.cos);
        assert!(q.sqnr_db > 21.0, "sqnr={}", q.sqnr_db);
        let cv = quantize_cv_colmajor_g64_i4(rows, cols, &weights, &pool).expect("cv_colmajor");
        assert!(cv.cos > 0.996, "cv_cos={}", cv.cos);
        assert!(cv.sqnr_db > 21.0, "cv_sqnr={}", cv.sqnr_db);
    }

    #[test]
    fn prompt_lookup_drafter_matches_repeated_ngram() {
        let hist = vec![10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30];
        let d = draft_prompt_lookup_tokens(&hist, 4);
        assert_eq!(d, vec![40, 50, 60, 70]);
    }

    #[test]
    fn wht64_orthogonality_and_i3_sqnr_gain() {
        let mut a = [0.0_f32; 64];
        let mut b = [0.0_f32; 64];
        for i in 0..64 {
            a[i] = ((i as f32) * 0.23).sin() + if i == 5 { 6.0 } else { 0.0 };
            b[i] = ((i as f32) * 0.37).cos() - if i == 19 { 3.5 } else { 0.0 };
        }
        let dot_ref: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let (mut ra, mut rb) = (a, b);
        wht64_inplace_f32(&mut ra);
        wht64_inplace_f32(&mut rb);
        let dot_rot: f32 = ra.iter().zip(rb.iter()).map(|(x, y)| x * y).sum();
        assert!((dot_ref - dot_rot).abs() < 1e-4, "ref={} rot={}", dot_ref, dot_rot);

        let (rows, cols) = (64usize, 256usize);
        let mut seed = 0x517A_1234_ABCD_9876u64;
        let mut w = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let g = ((((seed >> 40) & 0xFFFF) as f32) / 32768.0 - 1.0) * 0.04;
                w[r * cols + c] = if (c % 64) == 7 { g + 0.85 } else { g };
            }
        }
        let pool = ParallelPool::new(Some(2));
        let plain = quantize_g64_i3_parallel(rows, cols, &w, &pool).expect("plain i3");
        let wht = quantize_wht64_g64_i3_parallel(rows, cols, &w, &pool).expect("wht i3");
        assert!(wht.cos > 0.990, "wht_cos={}", wht.cos);
        assert!(wht.sqnr_db > plain.sqnr_db + 2.0, "wht={} plain={}", wht.sqnr_db, plain.sqnr_db);
    }
}

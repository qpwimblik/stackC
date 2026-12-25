//! Shared Neural Core (`deep_neural_core`) for `8x16 MiB` (`deep_brains`) and
//! `4x32 MiB` (`deep_coworkers`) architectures.
//!
//! Leaf Layer-1 utility module (`fan_out = 7`, `cycles = 0`, pure `std`, zero `.unwrap()` in runtime):
//! - Durable compressed binary I/O (`SLZ1 + rANS` via `write_durable_with_backup` + `.bak` fallback)
//!   and shared `NeuralBinCursor` binary codec.
//! - Uncapped Glicko-2 tracking & Fisher-importance slot ranking.
//! - Hyper-Focal `asinh` + Morton-Z / hierarchical `Poly4` Snake-Chebyshev page-local routing.
//! - `BalTrit64` SAM-lite gradient oscillation damping, TIES conflict-damped distillation,
//!   4D Glome $S^3$ rational-conic geodesic SLERP, and RWKV-7 Goose delta-rule state updates.
//! - Cross-tier `BalTrit64` consensus bus (`ClosedLoopFeedback`) grounded in `DEEP_CALC_KB.txt`,
//!   `DEEP_CALC_NEURAL_PIPE_QUEUE.txt`, `DEEP_CALC_NEURAL_NOTES.txt`, and peer reports.
//! - `TernaryTrunkShadow`: `W1.58A8` (`TL3` 1.667 bpw, `I2_S` 2.0 bpw, `BalTrit64Matrix` 2.0 bpw)
//!   CPU AVX2/POPCNT + NVIDIA CUDA (`nvcuda.dll`) inference & candidate screening.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use stackc::altbt_swar::{
    baltrit64_gemv_w158a8_rows, baltrit64_text_signature, i2s_act_sum, i2s_gemv_w158a8_rows,
    part1by1_64, tl3_gemv_w158a8_blocks, ActBitPlanes64, BalTrit64, BalTrit64Matrix,
    I2sTernaryMatrix, Tl3ActLut, Tl3TernaryMatrix,
};
use stackc::deep_io::{
    backup_sibling_path, read_compressed_bin, read_text_lossy, write_atomic_bytes,
    write_durable_with_backup, COMPRESSED_BIN_MAGIC,
};
use stackc::deep_lm4_cuda::{gpu_baltrit64_gemv_w158a8, probe_lm4_gpu_status};
use stackc::ecstatica_engine::simd_lerp_inplace_f32;
use stackc::hyperfocal::{hf_4d_glome_lift_f32, hf_asinh_fast_f32, hf_impulse_falloff_f32};
use stackc::poly_swar::poly4_snake_enc;
use stackc::sae;

// ============================================================================
// 1. Durable Compressed Binary I/O & Shared Codec
// ============================================================================

/// Compresses `raw` with SLZ1 + rANS (`SCCZ1`) when smaller and writes atomically with `.bak` sibling.
pub fn write_compressed_bin_durable(path: &Path, raw: &[u8]) -> Result<(), String> {
    let slz = sae::sc_sae_rt::lzss_compress(raw);
    let comp = sae::sc_sae_rt::rans_compress(&slz);
    let payload_buf;
    let payload: &[u8] = if comp.len() + 12 < raw.len() {
        let mut out = Vec::with_capacity(12 + comp.len());
        out.extend_from_slice(COMPRESSED_BIN_MAGIC);
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&comp);
        payload_buf = out;
        &payload_buf
    } else {
        raw
    };
    write_durable_with_backup(path, payload)?;
    let bak = backup_sibling_path(path);
    if !bak.is_file() {
        write_atomic_bytes(&bak, payload)?;
    }
    Ok(())
}

/// Reads a compressed/raw binary checkpoint matching `expected_magic`, falling back to `.bak` on corruption/missing primary.
pub fn read_compressed_bin_durable(
    path: &Path,
    expected_magic: &[u8],
    max_raw_bytes: usize,
) -> Result<(Vec<u8>, bool), String> {
    if let Ok(bytes) = read_compressed_bin(path, max_raw_bytes) {
        if !bytes.is_empty() && bytes.starts_with(expected_magic) {
            return Ok((bytes, false));
        }
    }
    let bak = backup_sibling_path(path);
    match read_compressed_bin(&bak, max_raw_bytes) {
        Ok(bytes) if !bytes.is_empty() && bytes.starts_with(expected_magic) => Ok((bytes, true)),
        Ok(_) => Err("invalid_backup_magic".to_string()),
        Err(e) => Err(e),
    }
}

#[inline]
pub fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_f64(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    put_u32(buf, b.len() as u32);
    buf.extend_from_slice(b);
}

pub struct NeuralBinCursor<'a> {
    pub data: &'a [u8],
    pub pos: usize,
}

impl<'a> NeuralBinCursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn read_bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.data.len() {
            return None;
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Some(s)
    }

    pub fn read_u32(&mut self) -> Option<u32> {
        let b = self.read_bytes(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_u64(&mut self) -> Option<u64> {
        let b = self.read_bytes(8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn read_f32(&mut self) -> Option<f32> {
        let b = self.read_bytes(4)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_f64(&mut self) -> Option<f64> {
        let b = self.read_bytes(8)?;
        Some(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn read_str(&mut self) -> Option<String> {
        let len = self.read_u32()? as usize;
        if len > 16384 {
            return None;
        }
        let b = self.read_bytes(len)?;
        Some(String::from_utf8_lossy(b).into_owned())
    }
}

// ============================================================================
// 2. Uncapped Glicko-2 & Fisher-Importance Slot Retention
// ============================================================================

/// Uncapped Glicko-2 rating update (`[800, 9999]`, RD `[35, 350]`).
pub fn update_glicko_uncapped(
    rating: &mut f32,
    rd: &mut f32,
    opp_rating: f32,
    opp_rd: f32,
    score: f32,
    drift: f32,
) {
    let scale = 173.7178_f32;
    let mu = (*rating - 1500.0) / scale;
    let phi = (*rd / scale).clamp(0.18, 2.2);
    let phi_opp = (opp_rd / scale).clamp(0.18, 2.2);
    let mu_opp = (opp_rating - 1500.0) / scale;
    let pi2 = std::f32::consts::PI * std::f32::consts::PI;
    let g = 1.0 / (1.0 + 3.0 * phi_opp * phi_opp / pi2).sqrt();
    let e = 1.0 / (1.0 + (-g * (mu - mu_opp)).exp());
    let v = 1.0 / (g * g * e * (1.0 - e)).max(1e-4);
    let phi_star = (phi * phi + 0.04 + 0.08 * drift.max(0.0)).sqrt();
    let new_phi = 1.0 / (1.0 / (phi_star * phi_star) + 1.0 / v).sqrt();
    let new_mu = mu + new_phi * new_phi * g * (score - e);
    *rating = (1500.0 + new_mu * scale).clamp(800.0, 9999.0);
    *rd = (new_phi * scale).clamp(35.0, 350.0);
}

/// Ranks modified slot keys descending by Fisher importance (tie-broken by key ascending) and caps to `cap`.
pub fn rank_slots_by_fisher(
    modified: &HashSet<u32>,
    fisher: &HashMap<u32, f32>,
    cap: usize,
) -> Vec<u32> {
    let mut ranked: Vec<(u32, f32)> = modified
        .iter()
        .map(|&k| {
            let f = fisher.get(&k).copied().unwrap_or(0.0);
            (k, if f.is_finite() { f } else { 0.0 })
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(cap);
    ranked.into_iter().map(|(k, _)| k).collect()
}

// ============================================================================
// 3. Hyper-Focal Routing, Glome Lifts, SAM-Lite, RWKV-7, TIES, & S^3 SLERP
// ============================================================================

#[inline(always)]
pub fn hf_glome_lift(v: [f32; 3], center: [f32; 3], focus: f32) -> [f32; 4] {
    hf_4d_glome_lift_f32(v, center, focus)
}

#[inline]
pub fn hf_sha256_seed64(text: &str) -> u64 {
    let hex = sae::sc_sha256_str(text);
    u64::from_str_radix(hex.get(..16).unwrap_or("0"), 16).unwrap_or(1)
}

#[inline(always)]
pub fn hf_asinh_precond(g: f32, focus: f32) -> f32 {
    let f = focus.abs().max(0.25);
    hf_asinh_fast_f32(g * f) / f
}

/// Maps 2D grid coordinate `(gx, gy) in 0..64 x 0..64` to `0..4096` with strict 16x16 page locality (`slot / 256` constant inside each 16x16 tile).
#[inline(always)]
pub fn map_grid64_page_local(gx: usize, gy: usize, use_poly4_snake: bool) -> usize {
    let x = gx.min(63);
    let y = gy.min(63);
    if !use_poly4_snake {
        ((part1by1_64(x as u64) | (part1by1_64(y as u64) << 1)) as usize).min(4095)
    } else {
        let macro_page = poly4_snake_enc((x >> 4) as u8, (y >> 4) as u8) as usize;
        let mid = poly4_snake_enc(((x >> 2) & 3) as u8, ((y >> 2) & 3) as u8) as usize;
        let micro = poly4_snake_enc((x & 3) as u8, (y & 3) as u8) as usize;
        ((macro_page << 8) | (mid << 4) | micro).min(4095)
    }
}

/// Hyper-Focal `asinh` foveal compression + page-local 2D routing (Morton-Z or `Poly4` Snake-Chebyshev).
#[inline]
pub fn hf_route_2d_page_local(
    du: f32,
    dv: f32,
    focus: f32,
    use_poly4_snake: bool,
) -> ((usize, f32), (usize, f32)) {
    let foc = focus.abs().max(0.25);
    let inv_s = 1.0 / hf_asinh_fast_f32(3.6 * foc).max(1e-5);
    let u_c = (0.5 + 0.5 * (hf_asinh_fast_f32(du * foc) * inv_s)).clamp(0.0, 0.99999);
    let v_c = (0.5 + 0.5 * (hf_asinh_fast_f32(dv * foc) * inv_s)).clamp(0.0, 0.99999);
    let fx = (u_c * 63.0).clamp(0.0, 62.9999);
    let fy = (v_c * 63.0).clamp(0.0, 62.9999);
    let gx0 = fx as usize;
    let gy0 = fy as usize;
    let tx = fx - (gx0 as f32);
    let ty = fy - (gy0 as f32);

    let slot0 = map_grid64_page_local(gx0, gy0, use_poly4_snake);
    let (gx1, gy1) = if tx >= ty {
        ((gx0 + 1).min(63), gy0)
    } else {
        (gx0, (gy0 + 1).min(63))
    };
    let slot1 = map_grid64_page_local(gx1, gy1, use_poly4_snake);

    let d0 = tx * tx + ty * ty;
    let d1 = if tx >= ty {
        (1.0 - tx) * (1.0 - tx) + ty * ty
    } else {
        tx * tx + (1.0 - ty) * (1.0 - ty)
    };
    let l0 = hf_impulse_falloff_f32(d0, 2.4, 1.32);
    let l1 = hf_impulse_falloff_f32(d1, 2.4, 1.32);
    let inv = 1.0 / (l0 + l1).max(1e-6);
    ((slot0, l0 * inv), (slot1, l1 * inv))
}

/// `BalTrit64` SAM-lite gradient oscillation damping + Hyper-Focal `asinh` preconditioning + optional elastic anchor.
pub fn baltrit64_sam_lite_step(
    weights: &mut [f32],
    grads: &[f32],
    anchor: Option<&[f32]>,
    lr: f32,
    elastic_lambda: f32,
    clamp_abs: f32,
) {
    let n = weights.len().min(grads.len());
    let mut off = 0usize;
    while off < n {
        let len = (n - off).min(64);
        let w_blk = &mut weights[off..off + len];
        let g_blk = &grads[off..off + len];
        let w_trit = BalTrit64::from_f32_deadzone(w_blk, 0.02);
        let g_trit = BalTrit64::from_f32_deadzone(g_blk, 0.01);
        let osc_mask = w_trit.sign_conflict_mask(g_trit);

        for i in 0..len {
            let anc_pull = match anchor {
                Some(a) if off + i < a.len() => elastic_lambda * (w_blk[i] - a[off + i]),
                _ => 0.0,
            };
            let g_eff = hf_asinh_precond(g_blk[i] + anc_pull, 1.4);
            let conflict = ((osc_mask >> i) & 1) != 0;
            let eff_lr = if conflict { lr * 0.55 } else { lr };
            let decay = if conflict { 0.9985 } else { 1.0 };
            let next_w = w_blk[i] * decay - eff_lr * g_eff;
            w_blk[i] = if next_w.is_finite() {
                next_w.clamp(-clamp_abs, clamp_abs)
            } else {
                w_blk[i]
            };
        }
        off += len;
    }
}

/// RWKV-7 Goose generalized delta-rule `O(1)` state update gated by `BalTrit64` dead-zone & conflict retention.
pub fn rwkv7_baltrit_state_step(h: &mut [f32; 64], x: &[f32; 64], base_lr: f32) {
    let mut proj = 0.0_f32;
    for i in 0..64 {
        proj += h[i] * x[i];
    }
    proj = proj.clamp(-2.0, 2.0);
    let kappa = 0.22_f32;
    let h_trit = BalTrit64::from_f32_deadzone(h, 0.12);
    let x_trit = BalTrit64::from_f32_deadzone(x, 0.08);
    let conflict_mask = h_trit.sign_conflict_mask(x_trit);
    let x_active_mask = x_trit.pos | x_trit.neg;
    for i in 0..64 {
        let xi = x[i];
        let bit = 1u64 << i;
        let x_dead = (x_active_mask & bit) == 0;
        let is_conflict = (conflict_mask & bit) != 0;
        let w_base = 0.58_f32 + 0.32_f32 / (1.0 + (xi * 2.5).abs());
        let w_t = if x_dead {
            w_base.max(0.94)
        } else if is_conflict {
            (w_base + 0.18).min(0.95)
        } else {
            w_base
        };
        let z = xi * 3.0;
        let sig = 0.5 + 0.5 * (z / (1.0 + z.abs()));
        let a_base = (base_lr * (0.70 + 0.60 * sig)).clamp(0.05, 0.65);
        let a_t = if x_dead {
            a_base * 0.25
        } else if is_conflict {
            a_base * 0.55
        } else {
            a_base
        };
        h[i] = (w_t * h[i] + a_t * (xi - kappa * proj * xi)).clamp(-4.0, 4.0);
    }
}

/// 64-way `BalTrit64` TIES conflict-damped distillation (`0.25*t` on conflict, `1.15*t` on strong agreement).
pub fn ties_distill_slice(dst: &mut [f32], teacher: &[f32], base_t: f32, clamp_abs: f32) {
    let n = dst.len().min(teacher.len());
    let mut delta = [0.0_f32; 64];
    let mut off = 0usize;
    while off < n {
        let len = (n - off).min(64);
        let a_t = BalTrit64::from_f32_deadzone(&dst[off..off + len], 0.02);
        for i in 0..len {
            delta[i] = teacher[off + i] - dst[off + i];
        }
        let d_t = BalTrit64::from_f32_deadzone(&delta[..len], 0.01);
        let conflict = a_t.sign_conflict_mask(d_t);
        let net_agree = a_t.dot_i32(d_t);
        let agree_t = if net_agree >= 16 {
            (base_t * 1.15).min(0.88)
        } else {
            base_t.clamp(0.05, 0.90)
        };
        if conflict == 0 {
            simd_lerp_inplace_f32(&mut dst[off..off + len], &teacher[off..off + len], agree_t);
        } else {
            let damp_t = base_t * 0.25;
            for i in 0..len {
                let eff_t = if ((conflict >> i) & 1) != 0 {
                    damp_t
                } else {
                    agree_t
                };
                dst[off + i] += (teacher[off + i] - dst[off + i]) * eff_t;
            }
        }
        for v in &mut dst[off..off + len] {
            *v = v.clamp(-clamp_abs, clamp_abs);
        }
        off += len;
    }
}

/// 4D Glome $S^3$ norm-preserving geodesic SLERP warped by rational conic weight `conic_w` and TIES conflict damping.
pub fn slerp_4d_glome_slice(
    dst: &mut [f32],
    teacher: &[f32],
    t: f32,
    conic_w: f32,
    clamp_abs: f32,
) {
    let n = dst.len().min(teacher.len());
    let tc = t.clamp(0.0, 1.0);
    let damp_t = tc * 0.35;
    let mut delta = [0.0_f32; 64];
    let mut off = 0usize;
    while off < n {
        let len = (n - off).min(64);
        let a_t = BalTrit64::from_f32_deadzone(&dst[off..off + len], 0.02);
        for i in 0..len {
            delta[i] = teacher[off + i] - dst[off + i];
        }
        let d_t = BalTrit64::from_f32_deadzone(&delta[..len], 0.01);
        let cmask = a_t.sign_conflict_mask(d_t);

        let n_quads = len / 4;
        for q in 0..n_quads {
            let qo = off + q * 4;
            let nib = (cmask >> (q * 4)) & 0xF;
            let qt = if nib != 0 { damp_t } else { tc };
            let omt = 1.0 - qt;
            let num = 2.0 * omt * qt * conic_w * 0.5 + qt * qt;
            let den = (omt * omt + 2.0 * omt * qt * conic_w + qt * qt).max(1e-6);
            let s = (num / den).clamp(0.0, 1.0);

            let (a0, a1, a2, a3) = (dst[qo], dst[qo + 1], dst[qo + 2], dst[qo + 3]);
            let (b0, b1, b2, b3) = (teacher[qo], teacher[qo + 1], teacher[qo + 2], teacher[qo + 3]);
            let na = (a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3).sqrt();
            let nb = (b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3).sqrt();
            if na < 1e-6 || nb < 1e-6 {
                dst[qo] = (a0 + (b0 - a0) * s).clamp(-clamp_abs, clamp_abs);
                dst[qo + 1] = (a1 + (b1 - a1) * s).clamp(-clamp_abs, clamp_abs);
                dst[qo + 2] = (a2 + (b2 - a2) * s).clamp(-clamp_abs, clamp_abs);
                dst[qo + 3] = (a3 + (b3 - a3) * s).clamp(-clamp_abs, clamp_abs);
                continue;
            }
            let (ia, ib) = (1.0 / na, 1.0 / nb);
            let ua = [a0 * ia, a1 * ia, a2 * ia, a3 * ia];
            let ub = [b0 * ib, b1 * ib, b2 * ib, b3 * ib];
            let dot = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2] + ua[3] * ub[3];
            let theta = dot.clamp(-0.9999, 0.9999).acos();
            let sin_t = theta.sin();
            let target_r = na * (1.0 - s) + nb * s;
            if sin_t > 1e-4 {
                let wa = ((1.0 - s) * theta).sin() / sin_t;
                let wb = (s * theta).sin() / sin_t;
                for j in 0..4 {
                    dst[qo + j] = ((wa * ua[j] + wb * ub[j]) * target_r).clamp(-clamp_abs, clamp_abs);
                }
            } else {
                let mut lx = [0.0_f32; 4];
                for j in 0..4 {
                    lx[j] = ua[j] + (ub[j] - ua[j]) * s;
                }
                let ln = (lx[0] * lx[0] + lx[1] * lx[1] + lx[2] * lx[2] + lx[3] * lx[3])
                    .sqrt()
                    .max(1e-6);
                let scale = target_r / ln;
                for j in 0..4 {
                    dst[qo + j] = (lx[j] * scale).clamp(-clamp_abs, clamp_abs);
                }
            }
        }
        for j in (off + n_quads * 4)..(off + len) {
            dst[j] = (dst[j] + (teacher[j] - dst[j]) * tc).clamp(-clamp_abs, clamp_abs);
        }
        off += len;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MergeGridSpec {
    pub tau: f32,
    pub fisher_frac: f32,
    pub conic_w: f32,
    pub use_slerp: bool,
}

pub const MERGE_GRID_SPECS: [MergeGridSpec; 7] = [
    MergeGridSpec { tau: 0.16, fisher_frac: 0.45, conic_w: 1.00, use_slerp: false },
    MergeGridSpec { tau: 0.25, fisher_frac: 0.65, conic_w: 1.00, use_slerp: false },
    MergeGridSpec { tau: 0.36, fisher_frac: 0.85, conic_w: 1.00, use_slerp: false },
    MergeGridSpec { tau: 0.52, fisher_frac: 1.00, conic_w: 1.00, use_slerp: false },
    MergeGridSpec { tau: 0.22, fisher_frac: 0.60, conic_w: 1.20, use_slerp: true },
    MergeGridSpec { tau: 0.36, fisher_frac: 0.85, conic_w: 1.15, use_slerp: true },
    MergeGridSpec { tau: 0.54, fisher_frac: 1.00, conic_w: 0.95, use_slerp: true },
];

// ============================================================================
// 4. Cross-Tier BalTrit64 Consensus Bus & Closed-Loop Telemetry
// ============================================================================

#[inline]
pub fn format_trit64_hex(t: BalTrit64) -> String {
    format!("{:016x}:{:016x}", t.pos, t.neg)
}

#[inline]
pub fn parse_trit64_hex(s: &str) -> Option<BalTrit64> {
    let (p_hex, n_hex) = s.trim().split_once(':')?;
    let p = u64::from_str_radix(p_hex, 16).ok()?;
    let n = u64::from_str_radix(n_hex, 16).ok()?;
    Some(BalTrit64::new(p, n))
}

#[derive(Clone, Debug, Default)]
pub struct ClosedLoopFeedback {
    pub kb_present: bool,
    pub models_avg_ms: f32,
    pub sae_dup_grp: f32,
    pub solver_pressure: f32,
    pub hf_conic_cull: f32,
    pub pipe_admit_rate: f32,
    pub pipe_pos_ratio: f32,
    pub lm4_val_loss: f32,
    pub sub_reward_bias: HashMap<String, f32>,
    pub context_trit64: BalTrit64,
    pub peer_brains_trit64: BalTrit64,
    pub peer_cw_trit64: BalTrit64,
}

fn parse_kb_feedback(ws: &Path, out: &mut ClosedLoopFeedback) {
    let Some(txt) = read_text_lossy(&ws.join("DEEP_CALC_KB.txt")) else {
        return;
    };
    out.kb_present = true;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("ENGINE|").or_else(|| line.strip_prefix("ENGINE:")) {
            for tok in rest.split('|') {
                if let Some(v) = tok.strip_prefix("models_avg=") {
                    if let Ok(ms) = v.trim_end_matches("ms").parse::<f32>() {
                        out.models_avg_ms = ms;
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("SAE|").or_else(|| line.strip_prefix("SAE:")) {
            for tok in rest.split('|') {
                if let Some(v) = tok.strip_prefix("dup_grp=") {
                    if let Ok(dg) = v.trim().parse::<f32>() {
                        out.sae_dup_grp = dg;
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("SOLVER|") {
            let ok = rest.contains("ok=true");
            let altbt_ok = rest.contains("altbt64=ok");
            out.solver_pressure = if ok && altbt_ok { 0.14 } else { 0.72 };
        } else if let Some(rest) = line.strip_prefix("HF_CONIC|") {
            for tok in rest.split('|') {
                if let Some(v) = tok.strip_prefix("cull=") {
                    if let Ok(c) = v.trim_end_matches('%').parse::<f32>() {
                        out.hf_conic_cull = (c / 100.0).clamp(0.0, 1.0);
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("LM4_256M|") {
            for tok in rest.split('|') {
                if let Some(v) = tok.strip_prefix("val=") {
                    if let Ok(vl) = v.trim().parse::<f32>() {
                        out.lm4_val_loss = vl;
                    }
                }
            }
        }
    }
}

fn parse_pipe_feedback(ws: &Path, out: &mut ClosedLoopFeedback) {
    let Some(txt) = read_text_lossy(&ws.join("DEEP_CALC_NEURAL_PIPE_QUEUE.txt")) else {
        return;
    };
    let mut sub_counts: HashMap<String, (f32, f32)> = HashMap::new();
    let mut total_tasks = 0.0_f32;
    let mut admit_tasks = 0.0_f32;
    let mut tot_pos = 0.0_f32;
    let mut tot_neg = 0.0_f32;
    for line in txt.lines() {
        let Some(rest) = line.strip_prefix("T|") else {
            continue;
        };
        let parts: Vec<&str> = rest.split('|').collect();
        if parts.len() < 14 {
            continue;
        }
        total_tasks += 1.0;
        let sub = parts[2].trim();
        let verdict = parts[11].trim();
        if verdict == "ADMIT" {
            admit_tasks += 1.0;
        }
        let fb_pos = parts[12].trim().parse::<f32>().unwrap_or(0.0);
        let fb_neg = parts[13].trim().parse::<f32>().unwrap_or(0.0);
        tot_pos += fb_pos;
        tot_neg += fb_neg;
        if !sub.is_empty() {
            let entry = sub_counts.entry(sub.to_string()).or_insert((0.0, 0.0));
            entry.0 += fb_pos;
            entry.1 += fb_neg;
        }
    }
    if total_tasks > 0.0 {
        out.pipe_admit_rate = (admit_tasks / total_tasks).clamp(0.0, 1.0);
    }
    if tot_pos + tot_neg > 0.0 {
        out.pipe_pos_ratio = (tot_pos / (tot_pos + tot_neg)).clamp(0.0, 1.0);
    }
    for (sub, (pos, neg)) in sub_counts {
        let bias = ((pos - neg) / (pos + neg + 2.0)).clamp(-0.5, 0.5);
        out.sub_reward_bias.insert(sub, bias);
    }
}

fn parse_peer_trit64(ws: &Path, file: &str, prefix: &str) -> BalTrit64 {
    let Ok(txt) = fs::read_to_string(ws.join(file)) else {
        return BalTrit64::ZERO;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            for kv in rest.split('|') {
                if let Some(v) = kv.strip_prefix("trit64=") {
                    if let Some(t) = parse_trit64_hex(v) {
                        return t;
                    }
                }
            }
        }
    }
    BalTrit64::ZERO
}

impl ClosedLoopFeedback {
    pub fn load(ws: &Path) -> Self {
        let mut out = Self {
            models_avg_ms: 21.0,
            sae_dup_grp: 0.0,
            solver_pressure: 0.16,
            hf_conic_cull: 0.50,
            pipe_admit_rate: 0.15,
            pipe_pos_ratio: 0.65,
            lm4_val_loss: 2.0,
            ..Self::default()
        };
        parse_kb_feedback(ws, &mut out);
        parse_pipe_feedback(ws, &mut out);
        out.peer_brains_trit64 = parse_peer_trit64(ws, "DEEP_CALC_BRAINS_REPORT.txt", "DCBR1|");
        out.peer_cw_trit64 = parse_peer_trit64(ws, "DEEP_CALC_COWORKERS32_REPORT.txt", "DCCW1|");

        let mut ctx_buf = String::with_capacity(1024);
        if let Some(notes) = read_text_lossy(&ws.join("DEEP_CALC_NEURAL_NOTES.txt")) {
            for l in notes.lines().skip(1).take(10) {
                ctx_buf.push_str(l);
                ctx_buf.push(' ');
            }
        }
        if let Some(sigs) = read_text_lossy(&ws.join("DEEP_CALC_BOT_WORK_SIGNALS.txt")) {
            for l in sigs.lines().rev().take(6) {
                ctx_buf.push_str(l);
                ctx_buf.push(' ');
            }
        }
        if let Some(good) = read_text_lossy(&ws.join("DEEP_CALC_GOOD_RESULTS.txt")) {
            for l in good.lines().rev().take(6) {
                ctx_buf.push_str(l);
                ctx_buf.push(' ');
            }
        }
        out.context_trit64 = baltrit64_text_signature(&ctx_buf);
        out
    }

    pub fn reward_bias_for(&self, sub: &str) -> f32 {
        self.sub_reward_bias.get(sub).copied().unwrap_or(0.0)
    }
}

/// Fuses local, peer-tier, and context `BalTrit64` packets via 3-valued majority vote and reports conflict count.
#[inline]
pub fn fuse_cross_tier_consensus(
    local: BalTrit64,
    peer: BalTrit64,
    context: BalTrit64,
) -> (BalTrit64, u32) {
    let maj = BalTrit64::majority3(local, peer, context);
    let conflict = (local.sign_conflict_mask(peer) | local.sign_conflict_mask(context)).count_ones();
    (maj, conflict)
}

// ============================================================================
// 5. Ternary W1.58A8 Inference Shadow (TL3 / I2_S / BalTrit64 + CUDA PTX)
// ============================================================================

#[derive(Clone, Debug)]
pub struct TernaryTrunkShadow {
    pub rows: usize, // 128 (64 gate + 64 val)
    pub cols: usize, // 256
    pub tl3: Tl3TernaryMatrix,
    pub i2s: I2sTernaryMatrix,
    pub bt64: BalTrit64Matrix,
    pub row_scales: Vec<f32>,
}

fn quantize_matrix_rows_w158(w_gate: &[f32], w_val: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    let total_rows = rows * 2;
    let mut trits = vec![0i8; total_rows * cols];
    let mut scales = vec![1.0_f32; total_rows];
    for r in 0..total_rows {
        let src = if r < rows {
            let off = r * cols;
            w_gate.get(off..off + cols)
        } else {
            let off = (r - rows) * cols;
            w_val.get(off..off + cols)
        };
        let Some(row) = src else {
            continue;
        };
        let mean_abs = row.iter().map(|v| v.abs()).sum::<f32>() / (cols.max(1) as f32);
        let thresh = (mean_abs * 0.5).max(1e-5);
        let mut sum_active = 0.0_f32;
        let mut cnt_active = 0usize;
        let dst = &mut trits[r * cols..(r + 1) * cols];
        for (c, &v) in row.iter().enumerate() {
            if v > thresh {
                dst[c] = 1;
                sum_active += v;
                cnt_active += 1;
            } else if v < -thresh {
                dst[c] = -1;
                sum_active += -v;
                cnt_active += 1;
            }
        }
        scales[r] = if cnt_active > 0 {
            (sum_active / (cnt_active as f32)).max(1e-5)
        } else {
            mean_abs.max(1e-5)
        };
    }
    (trits, scales)
}

impl TernaryTrunkShadow {
    pub fn from_swiglu(w_gate: &[f32], w_val: &[f32], rows: usize, cols: usize) -> Self {
        let (trits, row_scales) = quantize_matrix_rows_w158(w_gate, w_val, rows, cols);
        let total_rows = rows * 2;
        Self {
            rows: total_rows,
            cols,
            tl3: Tl3TernaryMatrix::from_trits_i8(total_rows, cols, &trits),
            i2s: I2sTernaryMatrix::from_trits_i8(total_rows, cols, &trits),
            bt64: BalTrit64Matrix::from_trits_i8(total_rows, cols, &trits),
            row_scales,
        }
    }

    pub fn quantize_act_i8(x: &[f32]) -> (Vec<i8>, f32) {
        let mut max_abs = 0.0_f32;
        for &v in x {
            let av = v.abs();
            if av.is_finite() && av > max_abs {
                max_abs = av;
            }
        }
        let scale = if max_abs > 1e-6 { max_abs / 127.0 } else { 1.0 };
        let inv = 1.0 / scale;
        let q = x
            .iter()
            .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
            .collect();
        (q, scale)
    }

    fn swiglu_from_i32_rows(&self, raw: &[i32], act_scale: f32, b_trunk: &[f32]) -> [f32; 64] {
        let half = (self.rows / 2).min(64);
        let mut h = [0.0_f32; 64];
        for i in 0..half {
            let b = b_trunk.get(i).copied().unwrap_or(0.0);
            let pg = ((raw[i] as f32) * act_scale * self.row_scales[i] + b).clamp(-12.0, 12.0);
            let vl = (raw[half + i] as f32) * act_scale * self.row_scales[half + i];
            let sig = 1.0 / (1.0 + (-pg).exp());
            h[i] = (pg * sig) * vl;
        }
        h
    }

    pub fn eval_swiglu_tl3(&self, e: &[f32], b_trunk: &[f32]) -> [f32; 64] {
        let (qx, act_scale) = Self::quantize_act_i8(e);
        let lut = Tl3ActLut::from_i8(&qx);
        let mut raw = vec![0i32; self.tl3.block_rows * 32];
        tl3_gemv_w158a8_blocks(&self.tl3, 0, self.tl3.block_rows, &lut, &mut raw);
        self.swiglu_from_i32_rows(&raw, act_scale, b_trunk)
    }

    pub fn eval_swiglu_i2s(&self, e: &[f32], b_trunk: &[f32]) -> [f32; 64] {
        let (qx, act_scale) = Self::quantize_act_i8(e);
        let pad_len = self.i2s.blocks_per_row * 128;
        let mut xp = vec![0i8; pad_len];
        let copy_n = qx.len().min(pad_len);
        xp[..copy_n].copy_from_slice(&qx[..copy_n]);
        let x_sum = i2s_act_sum(&xp);
        let mut raw = vec![0i32; self.rows];
        i2s_gemv_w158a8_rows(&self.i2s, 0, self.rows, &xp, x_sum, &mut raw);
        self.swiglu_from_i32_rows(&raw, act_scale, b_trunk)
    }

    pub fn eval_swiglu_baltrit_or_gpu(&self, e: &[f32], b_trunk: &[f32]) -> ([f32; 64], bool) {
        let (qx, act_scale) = Self::quantize_act_i8(e);
        let planes = ActBitPlanes64::from_i8(&qx);
        if let Some((raw_gpu, _ms)) = gpu_baltrit64_gemv_w158a8(&self.bt64, &planes) {
            if raw_gpu.len() >= self.rows {
                return (self.swiglu_from_i32_rows(&raw_gpu, act_scale, b_trunk), true);
            }
        }
        let mut raw = vec![0i32; self.rows];
        baltrit64_gemv_w158a8_rows(&self.bt64, 0, self.rows, &planes, &mut raw);
        (self.swiglu_from_i32_rows(&raw, act_scale, b_trunk), false)
    }

    /// Verifies bit-exact integer GEMV parity across `TL3`, `I2_S`, CPU `BalTrit64`, and CUDA PTX (if active).
    pub fn verify_w158_exact_parity(&self, e: &[f32]) -> (bool, bool) {
        let (qx, _) = Self::quantize_act_i8(e);
        let planes = ActBitPlanes64::from_i8(&qx);
        let mut raw_bt = vec![0i32; self.rows];
        baltrit64_gemv_w158a8_rows(&self.bt64, 0, self.rows, &planes, &mut raw_bt);

        let pad_len = self.i2s.blocks_per_row * 128;
        let mut xp = vec![0i8; pad_len];
        let copy_n = qx.len().min(pad_len);
        xp[..copy_n].copy_from_slice(&qx[..copy_n]);
        let x_sum = i2s_act_sum(&xp);
        let mut raw_i2s = vec![0i32; self.rows];
        i2s_gemv_w158a8_rows(&self.i2s, 0, self.rows, &xp, x_sum, &mut raw_i2s);

        let lut = Tl3ActLut::from_i8(&qx);
        let mut raw_tl3 = vec![0i32; self.tl3.block_rows * 32];
        tl3_gemv_w158a8_blocks(&self.tl3, 0, self.tl3.block_rows, &lut, &mut raw_tl3);

        let mut ok = raw_bt == raw_i2s && raw_bt == raw_tl3[..self.rows];
        let mut gpu_used = false;
        if probe_lm4_gpu_status().available {
            if let Some((raw_gpu, _)) = gpu_baltrit64_gemv_w158a8(&self.bt64, &planes) {
                gpu_used = true;
                if raw_gpu != raw_bt {
                    ok = false;
                }
            }
        }
        (ok, gpu_used)
    }
}

/// Batched `W1.58A8` screening of `K` candidate trunks against `ref_h` in one CUDA PTX or AVX2 `TL3` pass.
pub fn screen_merge_candidates_w158(
    cand_trunks: &[(&[f32], &[f32])],
    probe_e: &[f32; 256],
    ref_h: &[f32; 64],
    b_trunk: &[f32; 64],
) -> (Vec<usize>, bool) {
    let k = cand_trunks.len();
    if k == 0 {
        return (Vec::new(), false);
    }
    let rows_per = 128usize;
    let cols = 256usize;
    let total_rows = k * rows_per;
    let mut all_trits = vec![0i8; total_rows * cols];
    let mut all_scales = vec![1.0_f32; total_rows];

    for (ci, &(wg, wv)) in cand_trunks.iter().enumerate() {
        let (trits, scales) = quantize_matrix_rows_w158(wg, wv, 64, cols);
        let r_off = ci * rows_per;
        all_trits[r_off * cols..(r_off + rows_per) * cols].copy_from_slice(&trits);
        all_scales[r_off..r_off + rows_per].copy_from_slice(&scales);
    }

    let (qx, act_scale) = TernaryTrunkShadow::quantize_act_i8(probe_e);
    let mut raw_out = vec![0i32; total_rows];
    let mut gpu_used = false;

    if probe_lm4_gpu_status().available {
        let bt = BalTrit64Matrix::from_trits_i8(total_rows, cols, &all_trits);
        let planes = ActBitPlanes64::from_i8(&qx);
        if let Some((gpu_raw, _)) = gpu_baltrit64_gemv_w158a8(&bt, &planes) {
            if gpu_raw.len() >= total_rows {
                raw_out.copy_from_slice(&gpu_raw[..total_rows]);
                gpu_used = true;
            }
        }
    }
    if !gpu_used {
        let tl3 = Tl3TernaryMatrix::from_trits_i8(total_rows, cols, &all_trits);
        let lut = Tl3ActLut::from_i8(&qx);
        let mut padded = vec![0i32; tl3.block_rows * 32];
        tl3_gemv_w158a8_blocks(&tl3, 0, tl3.block_rows, &lut, &mut padded);
        raw_out.copy_from_slice(&padded[..total_rows]);
    }

    let mut scored: Vec<(usize, f32)> = (0..k)
        .map(|ci| {
            let r_off = ci * rows_per;
            let mut mse = 0.0_f32;
            for i in 0..64 {
                let pg = ((raw_out[r_off + i] as f32) * act_scale * all_scales[r_off + i] + b_trunk[i])
                    .clamp(-12.0, 12.0);
                let vl = (raw_out[r_off + 64 + i] as f32) * act_scale * all_scales[r_off + 64 + i];
                let h_i = (pg / (1.0 + (-pg).exp())) * vl;
                let d = h_i - ref_h[i];
                mse += d * d;
            }
            (ci, mse)
        })
        .collect();
    scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    (scored.into_iter().map(|(idx, _)| idx).collect(), gpu_used)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glicko_uncapped_climbs_past_2800_and_fisher_retains_top_heads() {
        let mut r = 2800.0_f32;
        let mut rd = 85.0_f32;
        for _ in 0..8 {
            update_glicko_uncapped(&mut r, &mut rd, 2850.0, 90.0, 0.90, 0.2);
        }
        assert!(r > 2900.0, "expected uncapped rating > 2900, got {}", r);

        let mut modified = HashSet::new();
        let mut fisher = HashMap::new();
        for s in 0..300u32 {
            let key = s; // head 0
            modified.insert(key);
            fisher.insert(key, 0.01 * (s as f32));
        }
        let head3_key = (3u32 << 12) | 42;
        modified.insert(head3_key);
        fisher.insert(head3_key, 99.0);
        let kept = rank_slots_by_fisher(&modified, &fisher, 256);
        assert_eq!(kept.len(), 256);
        assert_eq!(kept[0], head3_key);
    }

    #[test]
    fn poly4_snake_routing_is_page_local_and_sam_ties_slerp_work() {
        for gx in 0..64usize {
            for gy in 0..64usize {
                let s = map_grid64_page_local(gx, gy, true);
                let tile_page = s / 256;
                let s_corner = map_grid64_page_local(gx & !15, gy & !15, true);
                assert_eq!(tile_page, s_corner / 256, "tile ({},{}) broke 16x16 locality", gx, gy);
            }
        }
        let mut dst = vec![0.40_f32; 128];
        let mut teacher = vec![0.65_f32; 128];
        for i in 0..16 {
            teacher[i] = -0.75;
        }
        let mut slerp_dst = dst.clone();
        ties_distill_slice(&mut dst, &teacher, 0.40, 2.5);
        assert!(dst[0] > 0.20, "conflict damped: {}", dst[0]);
        assert!(dst[24] > 0.48, "aligned progressed: {}", dst[24]);
        slerp_4d_glome_slice(&mut slerp_dst, &teacher, 0.35, 1.15, 2.5);
        assert!(slerp_dst.iter().all(|v| v.is_finite()));

        let mut w = vec![0.5_f32; 64];
        let g = vec![-0.4_f32; 64];
        baltrit64_sam_lite_step(&mut w, &g, None, 0.1, 0.0, 2.5);
        assert!(w[0] > 0.5 && w[0] < 0.6);
    }

    #[test]
    fn closed_loop_feedback_parses_pipe_kb_and_ternary_shadow_matches_exact() {
        let raw_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = if raw_root.join("games").is_dir() {
            raw_root
        } else {
            raw_root.parent().and_then(|p| p.parent()).map(|p| p.to_path_buf()).unwrap_or(raw_root)
        };
        let ws = root.join(format!("target/dnc_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&ws);
        fs::create_dir_all(&ws).expect("mkdir");
        fs::write(
            ws.join("DEEP_CALC_KB.txt"),
            "ENGINE|res=640x360|models_avg=19.5ms\nSAE|sae=25/25|dup_grp=0|stored=10\nSOLVER|ok=true|altbt64=ok\nHF_CONIC|cull=52.0%\n",
        )
        .expect("write kb");
        fs::write(
            ws.join("DEEP_CALC_NEURAL_PIPE_QUEUE.txt"),
            "DNPQ1|ver=1\nT|id1|src|engine||op|QUEUED|1|0|3.0|0.1|0.7|ADMIT|4|0||1|1|n\n",
        )
        .expect("write pipe");
        let fb = ClosedLoopFeedback::load(&ws);
        assert!((fb.models_avg_ms - 19.5).abs() < 1e-4);
        assert!((fb.sae_dup_grp - 0.0).abs() < 1e-4);
        assert!(fb.reward_bias_for("engine") > 0.3);
        let _ = fs::remove_dir_all(&ws);

        let wg: Vec<f32> = (0..(64 * 256)).map(|i| (((i * 17) % 19) as f32 - 9.0) * 0.05).collect();
        let wv: Vec<f32> = (0..(64 * 256)).map(|i| (((i * 31) % 23) as f32 - 11.0) * 0.04).collect();
        let shadow = TernaryTrunkShadow::from_swiglu(&wg, &wv, 64, 256);
        let e: [f32; 256] = std::array::from_fn(|i| ((i as f32) * 0.13).sin());
        let (parity_ok, _gpu) = shadow.verify_w158_exact_parity(&e);
        assert!(parity_ok, "W1.58A8 TL3/I2_S/BalTrit64/CUDA parity failed");
        let b = [0.0_f32; 64];
        let h_tl3 = shadow.eval_swiglu_tl3(&e, &b);
        let (ranked, _) = screen_merge_candidates_w158(&[(&wg, &wv)], &e, &h_tl3, &b);
        assert_eq!(ranked, vec![0]);
    }
}

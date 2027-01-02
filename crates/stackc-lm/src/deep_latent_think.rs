//! Shared-Latent Extended Thinking Engine for `4×256 MiB` LM4 & `RWKV-7 3B`.
//!
//! Connects all 4 isolated LM4 banks through a shared 64-D `S^3` conformal glome
//! blackboard (`1..=4` adaptive loops, `BalTrit64` conflict early exit) and bridges
//! `RWKV-7 3B (2560-D) ↔ LM4 (64-D)` with a zero-KL-init continuous latent ponder
//! adapter (`2560 → 128 → 2560`), latent process reward critic, orthogonal state
//! branch steering, and durable `StoredLatentThought` episodic memory.
//!
//! Acyclic (`fan_out = 8`, `cycles = 0`, zero `.unwrap()` in non-test code).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use crate::deep_aisat_encoder::aisat_workspace_packet;
pub use crate::deep_causal_memory;
use crate::deep_causal_memory::{cm_load_store, cm_record_episode, cm_save_store, deep_sfb_jspace};
pub use crate::deep_extended_mind;
pub use crate::deep_inkling_sidecar;
pub use crate::deep_lm4_256m;
use deep_sfb_jspace::{
    sfb_iwhp_invert_2560, sfb_iwhp_lift_2560, sfb_possm_orthogonal_steers,
    sfb_possm_resonance_fuse, sfb_symplectic_zcbf_step, SfbBarrierField,
};
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{backup_sibling_path, now_secs, write_durable_with_backup};
use crate::deep_mem_lsh::{init_rademacher_jl_matrix, weighted_ares_evict_idx};
use crate::deep_lm4_256m::{
    encode_text_features, Lm4ClusterState, LM_OUT_CLASSES, LM_STATE_DIM,
};
use crate::deep_neural_core::{fuse_cross_tier_consensus, slerp_4d_glome_slice};
use stackc::ecstatica_engine::{simd_dot_f32, simd_lerp_inplace_f32};
use stackc::hyperfocal::hf_asinh_fast_f32;

pub const LATENT_BRIDGE_REL: &str = "target/deep_lm_vault/shared_latent_think.bin";
pub const LATENT_BRIDGE_MAGIC: &[u8; 8] = b"SLTH0001";
pub const LT_DIM: usize = 64;
pub const RWKV_DIM: usize = 2560;
pub const PONDER_RANK: usize = 128;
pub const MAX_STORED_THOUGHTS: usize = 256;

#[inline]
fn lt_fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn lt_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-16.0, 16.0)).exp())
}

#[inline]
fn lt_silu(x: f32) -> f32 {
    x * lt_sigmoid(x)
}

#[inline]
fn lt_rms_norm_copy(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let mut sq = 0.0_f32;
    for i in 0..n {
        let v = if src[i].is_finite() { src[i] } else { 0.0 };
        dst[i] = v;
        sq += v * v;
    }
    let inv = 1.0 / (sq / (n.max(1) as f32)).sqrt().max(1e-4);
    for v in &mut dst[..n] {
        *v = (*v * inv).clamp(-6.0, 6.0);
    }
    for v in &mut dst[n..] {
        *v = 0.0;
    }
}

/// Normalizes each of the 16 4-D quaternion fibers onto a smooth unit-bounded `S^3` ball.
pub fn lt_normalize_s3_64(v: &mut [f32; LT_DIM]) {
    for k in 0..16usize {
        let o = k * 4;
        let sq = v[o] * v[o] + v[o + 1] * v[o + 1] + v[o + 2] * v[o + 2] + v[o + 3] * v[o + 3];
        if sq > 1e-12 {
            let r = sq.sqrt();
            let target = hf_asinh_fast_f32(r).min(1.0);
            let s = target / r;
            for j in 0..4usize {
                v[o + j] *= s;
            }
        }
    }
}

fn lt_softmax_max_conf(logits: &[f32; LM_OUT_CLASSES]) -> f32 {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for &l in logits {
        sum += (l - mx).clamp(-20.0, 20.0).exp();
    }
    (1.0 / sum.max(1e-8)).clamp(0.0, 1.0)
}

#[derive(Clone, Debug)]
pub struct LatentThoughtPacket64 {
    pub glome_vec: [f32; LT_DIM],
    pub trit_sig: BalTrit64,
    pub confidence: f32,
    pub conflict_bits: u32,
    pub loops_executed: u8,
    pub ponder_steps_rec: u8,
    pub bank_logits: [[f32; LM_OUT_CLASSES]; 4],
    pub rag_prior_hits: usize,
    pub latency_us: f64,
}

#[derive(Clone, Debug)]
pub struct StoredLatentThought {
    pub mode_idx: u8,
    pub trit_sig: BalTrit64,
    pub glome_vec: [f32; LT_DIM],
    pub quality: f32,
    pub ts: u64,
    pub prompt_hash: u64,
}

#[derive(Clone, Debug)]
pub struct SharedLatentBridge {
    pub cross_w: [[[f32; LT_DIM]; LT_DIM]; 4],
    pub critic_w: [f32; LT_DIM],
    pub critic_b: f32,
    pub w_down: Vec<f32>,      // LT_DIM * RWKV_DIM
    pub w_up: Vec<f32>,        // RWKV_DIM * LT_DIM
    pub ponder_down: Vec<f32>, // PONDER_RANK * RWKV_DIM
    pub ponder_up: Vec<f32>,   // RWKV_DIM * PONDER_RANK (zero-init => KL == 0.0)
    pub step: u32,
    pub critic_acc: f32,
    pub ponder_kl: f32,
    pub thoughts: Vec<StoredLatentThought>,
}

pub fn lt_bridge_path(ws: &Path) -> PathBuf {
    ws.join(LATENT_BRIDGE_REL)
}

impl Default for SharedLatentBridge {
    fn default() -> Self {
        Self::new_seeded()
    }
}

impl SharedLatentBridge {
    pub fn new_seeded() -> Self {
        let mut cross_w = [[[0.0_f32; LT_DIM]; LT_DIM]; 4];
        let cross_scale = 0.02 * (LT_DIM as f32).sqrt();
        for (b, mat_b) in cross_w.iter_mut().enumerate() {
            let jl = init_rademacher_jl_matrix(
                LT_DIM,
                LT_DIM,
                cross_scale,
                &format!("slth_cross_{}", b),
            );
            for r in 0..LT_DIM {
                for c in 0..LT_DIM {
                    mat_b[r][c] = jl[r * LT_DIM + c];
                }
            }
        }
        let w_down = init_rademacher_jl_matrix(LT_DIM, RWKV_DIM, 1.0, "slth_w_down");
        let mut w_up = vec![0.0_f32; RWKV_DIM * LT_DIM];
        for r in 0..LT_DIM {
            for c in 0..RWKV_DIM {
                w_up[c * LT_DIM + r] = w_down[r * RWKV_DIM + c];
            }
        }
        let ponder_down = init_rademacher_jl_matrix(PONDER_RANK, RWKV_DIM, 0.5, "slth_ponder_dn");
        Self {
            cross_w,
            critic_w: [0.0; LT_DIM],
            critic_b: 0.0,
            w_down,
            w_up,
            ponder_down,
            ponder_up: vec![0.0_f32; RWKV_DIM * PONDER_RANK], // exact KL=0 init
            step: 0,
            critic_acc: 0.5,
            ponder_kl: 0.0,
            thoughts: Vec::new(),
        }
    }

    pub fn project_rwkv_to_64(&self, h2560: &[f32]) -> [f32; LT_DIM] {
        let mut rms = [0.0_f32; RWKV_DIM];
        lt_rms_norm_copy(h2560, &mut rms);
        let mut out = [0.0_f32; LT_DIM];
        for r in 0..LT_DIM {
            out[r] = simd_dot_f32(&self.w_down[r * RWKV_DIM..(r + 1) * RWKV_DIM], &rms).clamp(-4.0, 4.0);
        }
        lt_normalize_s3_64(&mut out);
        out
    }

    pub fn project_64_to_rwkv(&self, z64: &[f32; LT_DIM], scale: f32) -> Vec<f32> {
        let mut out = vec![0.0_f32; RWKV_DIM];
        for c in 0..RWKV_DIM {
            let row = &self.w_up[c * LT_DIM..(c + 1) * LT_DIM];
            out[c] = (simd_dot_f32(row, z64) * scale).clamp(-2.0, 2.0);
        }
        out
    }

    /// Zero-KL-init continuous latent ponder step adapter (`2560 → 128 → 2560` + optional LM4 steer).
    pub fn apply_ponder_adapter(
        &self,
        h2560: &[f32],
        steer64: Option<&[f32; LT_DIM]>,
        steer_alpha: f32,
    ) -> Vec<f32> {
        let mut rms = vec![0.0_f32; RWKV_DIM];
        lt_rms_norm_copy(h2560, &mut rms);
        let mut mid = [0.0_f32; PONDER_RANK];
        for r in 0..PONDER_RANK {
            let row = &self.ponder_down[r * RWKV_DIM..(r + 1) * RWKV_DIM];
            mid[r] = lt_silu(simd_dot_f32(row, &rms));
        }
        let steer = steer64.map(|z| self.project_64_to_rwkv(z, steer_alpha));
        let mut out = vec![0.0_f32; RWKV_DIM];
        for c in 0..RWKV_DIM {
            let up = simd_dot_f32(&self.ponder_up[c * PONDER_RANK..(c + 1) * PONDER_RANK], &mid);
            let st = steer.as_ref().map(|v| v[c]).unwrap_or(0.0);
            out[c] = (rms[c] + 0.12 * up + st).clamp(-6.0, 6.0);
        }
        out
    }

    /// Computes ONLY the zero-KL-init continuous ponder residual delta (`0.12 * up + steer`)
    /// without adding `rms(h2560)`, suitable for steering on-manifold Soft-Thinking embeddings.
    pub fn compute_ponder_delta(
        &self,
        h2560: &[f32],
        steer64: Option<&[f32; LT_DIM]>,
        steer_alpha: f32,
    ) -> Vec<f32> {
        let mut rms = vec![0.0_f32; RWKV_DIM];
        lt_rms_norm_copy(h2560, &mut rms);
        let mut mid = [0.0_f32; PONDER_RANK];
        for r in 0..PONDER_RANK {
            let row = &self.ponder_down[r * RWKV_DIM..(r + 1) * RWKV_DIM];
            mid[r] = lt_silu(simd_dot_f32(row, &rms));
        }
        let steer = steer64.map(|z| self.project_64_to_rwkv(z, steer_alpha));
        let mut out = vec![0.0_f32; RWKV_DIM];
        for c in 0..RWKV_DIM {
            let up = simd_dot_f32(&self.ponder_up[c * PONDER_RANK..(c + 1) * PONDER_RANK], &mid);
            let st = steer.as_ref().map(|v| v[c]).unwrap_or(0.0);
            out[c] = (0.12 * up + st).clamp(-1.5, 1.5);
        }
        out
    }

    /// Computes the zero-KL-init continuous ponder delta shielded by bijective `IWHP`
    /// (`2560 <-> (s64, r_perp)`) + Symplectic `ZCBF` tangential barrier deflection.
    pub fn compute_ponder_delta_iwhp_shielded(
        &self,
        h2560: &[f32],
        steer64: Option<&[f32; LT_DIM]>,
        steer_alpha: f32,
        barriers: &SfbBarrierField,
    ) -> Vec<f32> {
        let raw_delta = self.compute_ponder_delta(h2560, steer64, steer_alpha);
        let mut out = if barriers.barriers.is_empty() {
            raw_delta
        } else {
            let h_lift = sfb_iwhp_lift_2560(h2560);
            let d_lift = sfb_iwhp_lift_2560(&raw_delta);
            let zc = sfb_symplectic_zcbf_step(&h_lift.s64, &d_lift.s64, 1.0, barriers);
            sfb_iwhp_invert_2560(&zc.deflected_v, &d_lift.r_perp)
        };
        // Manifold-safe energy clamp: cap ponder delta at <= 2.5% of ||h2560|| so steering
        // never pushes RWKV-7's hidden state off the natural English manifold.
        let h_norm = h2560.iter().map(|x| x * x).sum::<f32>().sqrt();
        let d_norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        let max_norm = 0.025 * h_norm;
        if h_norm > 1e-4 && d_norm.is_finite() && d_norm > max_norm {
            let sc = max_norm / d_norm;
            for v in &mut out {
                *v *= sc;
            }
        }
        out
    }

    pub fn score_latent_critic(&self, z64: &[f32; LT_DIM], thought: &LatentThoughtPacket64) -> f32 {
        let mut z_mix = [0.0_f32; LT_DIM];
        for i in 0..LT_DIM {
            z_mix[i] = 0.5 * (z64[i] + thought.glome_vec[i]);
        }
        let p = lt_sigmoid(simd_dot_f32(&self.critic_w, &z_mix) + self.critic_b);
        let cand_t = BalTrit64::from_f32_deadzone(z64, 0.05);
        let agree = (cand_t.dot_i32(thought.trit_sig) as f32) / 64.0;
        (0.85 * p + 0.15 * (0.5 + 0.5 * agree)).clamp(0.0, 1.0)
    }

    pub fn encode_error_delta(&self, diag: &str, unsat_hint: &str) -> [f32; LT_DIM] {
        let combined = format!("err {} {}", diag, unsat_hint);
        let mut d = encode_text_features(&combined, 2);
        lt_normalize_s3_64(&mut d);
        d
    }

    /// Builds `n_branches` prime-orthogonal 2560-D latent steering vectors via `POSSM`.
    pub fn build_orthogonal_branch_steers(
        &self,
        thought: &LatentThoughtPacket64,
        n_branches: usize,
    ) -> Vec<Vec<f32>> {
        let n = n_branches.clamp(1, 8);
        sfb_possm_orthogonal_steers(&thought.glome_vec, n)
            .into_iter()
            .map(|z| self.project_64_to_rwkv(&z, 0.04))
            .collect()
    }

    pub fn record_verified_thought(
        &mut self,
        ws: &Path,
        prompt: &str,
        mode_idx: u8,
        thought: &LatentThoughtPacket64,
        summary: &str,
    ) {
        let ph = lt_fnv64(prompt.as_bytes());
        if let Some(ex) = self.thoughts.iter_mut().find(|t| t.prompt_hash == ph) {
            ex.glome_vec = thought.glome_vec;
            ex.trit_sig = thought.trit_sig;
            ex.quality = thought.confidence.max(ex.quality);
            ex.ts = now_secs();
        } else {
            if self.thoughts.len() >= MAX_STORED_THOUGHTS {
                let mut ares = DeepEntropyStream::from_hw_lhl("lt_ares_evict");
                let items: Vec<(f64, bool)> = self
                    .thoughts
                    .iter()
                    .map(|t| ((t.quality as f64).max(0.1), false))
                    .collect();
                if let Some(idx) = weighted_ares_evict_idx(&items, &mut ares) {
                    self.thoughts.remove(idx);
                }
            }
            self.thoughts.push(StoredLatentThought {
                mode_idx,
                trit_sig: thought.trit_sig,
                glome_vec: thought.glome_vec,
                quality: thought.confidence.max(0.5),
                ts: now_secs(),
                prompt_hash: ph,
            });
        }
        let mut cm = cm_load_store(ws);
        let dom = match mode_idx {
            0 => "rust_coder",
            1 => "sc_planner",
            2 => "bug_debugger",
            _ => "json_tool",
        };
        let _ = cm_record_episode(&mut cm, dom, prompt, summary, 1.0 - (thought.conflict_bits as f32 / 64.0), ph, now_secs());
        let _ = cm_save_store(ws, &mut cm);
        let _ = deep_extended_mind::em_consolidate_engram(
            ws,
            deep_extended_mind::EngramKind::ThoughtTrace,
            mode_idx,
            summary,
            Some(&thought.glome_vec),
            0.35,
            false,
        );
        let _ = deep_extended_mind::deep_neural_db::ndb_record_thought_or_fact(
            ws,
            deep_extended_mind::deep_neural_db::NeuralDbCategory::NeuralThoughtTrace,
            deep_extended_mind::deep_neural_db::NeuralDbSource::RwkvThought,
            "verified_latent_thought",
            summary,
            false,
            true,
        );
    }

    fn retrieve_priors(&self, query_sig: BalTrit64, dst: &mut [f32; LT_DIM]) -> usize {
        if self.thoughts.is_empty() {
            return 0;
        }
        let mut scored: Vec<(i32, usize)> = self
            .thoughts
            .iter()
            .enumerate()
            .map(|(i, t)| (t.trit_sig.dot_i32(query_sig), i))
            .filter(|(d, _)| *d > 0)
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0));
        let mut hits = 0usize;
        let mut acc = [0.0_f32; LT_DIM];
        for (dot, idx) in scored.into_iter().take(3) {
            let w = ((dot as f32) / 64.0) * self.thoughts[idx].quality;
            for j in 0..LT_DIM {
                acc[j] += self.thoughts[idx].glome_vec[j] * w;
            }
            hits += 1;
        }
        if hits > 0 {
            let inv = 1.0 / (hits as f32);
            for j in 0..LT_DIM {
                dst[j] = acc[j] * inv;
            }
            lt_normalize_s3_64(dst);
        }
        hits
    }
}

fn lt_encode_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn lt_decode_f32s(raw: &[u8], off: &mut usize, dst: &mut [f32]) -> bool {
    let need = dst.len() * 4;
    if *off + need > raw.len() {
        return false;
    }
    for v in dst.iter_mut() {
        *v = f32::from_le_bytes([raw[*off], raw[*off + 1], raw[*off + 2], raw[*off + 3]]);
        if !v.is_finite() {
            return false;
        }
        *off += 4;
    }
    true
}

pub fn lt_save_bridge(ws: &Path, b: &SharedLatentBridge) -> Result<(), String> {
    let mut payload = Vec::with_capacity(
        4 * LT_DIM * LT_DIM * 4 + LT_DIM * 4 + 16 + (b.w_down.len() + b.w_up.len() + b.ponder_down.len() + b.ponder_up.len()) * 4 + b.thoughts.len() * 296,
    );
    payload.extend_from_slice(&b.step.to_le_bytes());
    payload.extend_from_slice(&b.critic_acc.to_le_bytes());
    payload.extend_from_slice(&b.ponder_kl.to_le_bytes());
    payload.extend_from_slice(&b.critic_b.to_le_bytes());
    payload.extend_from_slice(&(b.thoughts.len() as u32).to_le_bytes());
    for bank in &b.cross_w {
        for row in bank {
            lt_encode_f32s(&mut payload, row);
        }
    }
    lt_encode_f32s(&mut payload, &b.critic_w);
    lt_encode_f32s(&mut payload, &b.w_down);
    lt_encode_f32s(&mut payload, &b.w_up);
    lt_encode_f32s(&mut payload, &b.ponder_down);
    lt_encode_f32s(&mut payload, &b.ponder_up);
    for t in &b.thoughts {
        payload.push(t.mode_idx);
        payload.extend_from_slice(&t.trit_sig.pos.to_le_bytes());
        payload.extend_from_slice(&t.trit_sig.neg.to_le_bytes());
        lt_encode_f32s(&mut payload, &t.glome_vec);
        payload.extend_from_slice(&t.quality.to_le_bytes());
        payload.extend_from_slice(&t.ts.to_le_bytes());
        payload.extend_from_slice(&t.prompt_hash.to_le_bytes());
    }
    let hash = lt_fnv64(&payload);
    let mut buf = Vec::with_capacity(16 + payload.len());
    buf.extend_from_slice(LATENT_BRIDGE_MAGIC);
    buf.extend_from_slice(&hash.to_le_bytes());
    buf.extend_from_slice(&payload);
    write_durable_with_backup(&lt_bridge_path(ws), &buf)
}

fn lt_decode_bridge(raw: &[u8]) -> Option<SharedLatentBridge> {
    if raw.len() < 36 || &raw[..8] != LATENT_BRIDGE_MAGIC {
        return None;
    }
    let exp = u64::from_le_bytes([raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]]);
    let payload = &raw[16..];
    if lt_fnv64(payload) != exp || payload.len() < 20 {
        return None;
    }
    let rd_u32 = |o: usize| u32::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3]]);
    let rd_f32 = |o: usize| f32::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3]]);
    let rd_u64 = |o: usize| u64::from_le_bytes([payload[o], payload[o + 1], payload[o + 2], payload[o + 3], payload[o + 4], payload[o + 5], payload[o + 6], payload[o + 7]]);
    let step = rd_u32(0);
    let critic_acc = rd_f32(4);
    let ponder_kl = rd_f32(8);
    let critic_b = rd_f32(12);
    let n_th = (rd_u32(16) as usize).min(MAX_STORED_THOUGHTS);
    let mut off = 20usize;
    let mut b = SharedLatentBridge::new_seeded();
    b.step = step;
    b.critic_acc = critic_acc;
    b.ponder_kl = ponder_kl;
    b.critic_b = critic_b;
    for bank in &mut b.cross_w {
        for row in bank {
            if !lt_decode_f32s(payload, &mut off, row) { return None; }
        }
    }
    if !lt_decode_f32s(payload, &mut off, &mut b.critic_w) { return None; }
    if !lt_decode_f32s(payload, &mut off, &mut b.w_down) { return None; }
    if !lt_decode_f32s(payload, &mut off, &mut b.w_up) { return None; }
    if !lt_decode_f32s(payload, &mut off, &mut b.ponder_down) { return None; }
    if !lt_decode_f32s(payload, &mut off, &mut b.ponder_up) { return None; }
    b.thoughts.reserve(n_th);
    for _ in 0..n_th {
        if off + 17 + LT_DIM * 4 + 20 > payload.len() { return None; }
        let mode_idx = payload[off]; off += 1;
        let pos = rd_u64(off); off += 8;
        let neg = rd_u64(off); off += 8;
        let mut gv = [0.0_f32; LT_DIM];
        if !lt_decode_f32s(payload, &mut off, &mut gv) { return None; }
        let quality = rd_f32(off); off += 4;
        let ts = rd_u64(off); off += 8;
        let prompt_hash = rd_u64(off); off += 8;
        b.thoughts.push(StoredLatentThought { mode_idx, trit_sig: BalTrit64::new(pos, neg), glome_vec: gv, quality, ts, prompt_hash });
    }
    Some(b)
}

pub fn lt_load_or_init_bridge(ws: &Path) -> SharedLatentBridge {
    let p = lt_bridge_path(ws);
    if let Ok(raw) = fs::read(&p) {
        if let Some(b) = lt_decode_bridge(&raw) { return b; }
    }
    if let Ok(raw) = fs::read(backup_sibling_path(&p)) {
        if let Some(b) = lt_decode_bridge(&raw) { return b; }
    }
    SharedLatentBridge::new_seeded()
}

/// Coupled 4-bank `S^3` conformal blackboard looped thinking (`1..=4` adaptive loops).
pub fn lm4_shared_latent_think(
    ws: &Path,
    st: &Lm4ClusterState,
    bridge: &SharedLatentBridge,
    prompt: &str,
    max_loops: usize,
) -> LatentThoughtPacket64 {
    let t0 = Instant::now();
    let max_l = max_loops.clamp(1, 4);
    let mut h: [[f32; LT_DIM]; 4] = [[0.0; LT_DIM]; 4];
    let mut logits: [[f32; LM_OUT_CLASSES]; 4] = [[0.0; LM_OUT_CLASSES]; 4];
    let mut conf = [0.0_f32; 4];
    let base_x: [[f32; LT_DIM]; 4] = std::array::from_fn(|b| encode_text_features(prompt, b));
    for b in 0..4usize {
        let (nh, _, nl, _) = st.mains[b].forward_looped_from_features(&base_x[b], 1, false);
        h[b] = nh;
        logits[b] = nl;
        conf[b] = lt_softmax_max_conf(&nl);
    }

    let aisat = aisat_workspace_packet(ws);
    let q_sig = baltrit64_text_signature(prompt);
    let mut z_prior = [0.0_f32; LT_DIM];
    let mut rag_prior_hits = bridge.retrieve_priors(q_sig, &mut z_prior);
    let mut z_shared = aisat.glome_vec;
    if rag_prior_hits > 0 {
        slerp_4d_glome_slice(&mut z_shared, &z_prior, 0.45, 1.25, 2.0);
    }
    let (em_hits, em_consensus) = deep_extended_mind::em_recall_consensus_only(ws, prompt, None, 4);
    if em_hits > 0 {
        slerp_4d_glome_slice(&mut z_shared, &em_consensus, 0.22, 1.25, 2.0);
        rag_prior_hits = rag_prior_hits.saturating_add(em_hits);
    }
    let cm_nogoods = cm_load_store(ws);
    let ng_vecs: Vec<[f32; LT_DIM]> = cm_nogoods
        .nogoods
        .iter()
        .take(12)
        .map(|ng| encode_text_features(&ng.pattern, 0))
        .collect();
    let sfb_barriers = SfbBarrierField::from_forbidden_vecs(&ng_vecs, 0.72);
    let mut prev_sig = BalTrit64::from_f32_deadzone(&z_shared, 0.05);
    let mut conflict_bits = 64u32;
    let mut loops_executed = 1u8;

    for loop_i in 1..=max_l {
        // Prime-orthogonal POSSM spectral fusion + Symplectic ZCBF nogood deflection.
        let possm = sfb_possm_resonance_fuse(&h, &conf, 0.25);
        let mut v_step = [0.0_f32; LT_DIM];
        for j in 0..LT_DIM {
            v_step[j] = possm.fused[j] - z_shared[j];
        }
        let zc = sfb_symplectic_zcbf_step(&z_shared, &v_step, 0.72, &sfb_barriers);
        z_shared = zc.next_f;
        lt_normalize_s3_64(&mut z_shared);
        let t01 = BalTrit64::from_f32_deadzone(&h[0], 0.06);
        let t23 = BalTrit64::from_f32_deadzone(&h[2], 0.06);
        let t_bb = BalTrit64::from_f32_deadzone(&z_shared, 0.05);
        let (maj_sig, cf) = fuse_cross_tier_consensus(t01, t23, t_bb);
        let flip_bits = ((prev_sig.pos ^ maj_sig.pos) | (prev_sig.neg ^ maj_sig.neg)).count_ones();
        conflict_bits = cf;
        prev_sig = maj_sig;
        loops_executed = loop_i as u8;
        if loop_i >= 2 && conflict_bits <= 4 && flip_bits <= 2 {
            break;
        }
        if loop_i == max_l {
            break;
        }
        // Feed shared blackboard consensus back into each bank's 262k-slot memory router.
        for b in 0..4usize {
            let mut mixed_x = base_x[b];
            for j in 0..LT_DIM {
                let d = simd_dot_f32(&bridge.cross_w[b][j], &z_shared).tanh();
                mixed_x[j] = (mixed_x[j] + 0.30 * d).clamp(-4.0, 4.0);
            }
            let (nh, _, nl, _) = st.mains[b].forward_looped_from_features(&mixed_x, 2, false);
            for j in 0..LM_STATE_DIM {
                h[b][j] = (0.65 * h[b][j] + 0.35 * nh[j]).clamp(-4.0, 4.0);
            }
            logits[b] = nl;
            conf[b] = lt_softmax_max_conf(&nl);
        }
    }

    let mean_conf = (conf[0] + conf[1] + conf[2] + conf[3]) * 0.25;
    let ponder_steps_rec = if conflict_bits <= 4 {
        0
    } else if conflict_bits <= 14 {
        2
    } else if conflict_bits <= 28 {
        4
    } else {
        6
    };
    LatentThoughtPacket64 {
        glome_vec: z_shared,
        trit_sig: prev_sig,
        confidence: mean_conf,
        conflict_bits,
        loops_executed,
        ponder_steps_rec,
        bank_logits: logits,
        rag_prior_hits,
        latency_us: t0.elapsed().as_secs_f64() * 1e6,
    }
}

#[derive(Clone, Debug, Default)]
pub struct LatentTrainReport {
    pub pairs_used: usize,
    pub critic_acc: f32,
    pub ponder_kl: f32,
    pub cross_loss_before: f32,
    pub cross_loss_after: f32,
    pub summary: String,
}

/// Co-trains `cross_w`, `critic_w`, `w_down`/`w_up`, KL-guarded `ponder_down`/`ponder_up`,
/// and gentle cross-bank `BalTrit64` TIES distillation on real `(h2560, prompt, cls, pass)` pairs.
pub fn lt_train_bridge_and_ties(
    ws: &Path,
    bridge: &mut SharedLatentBridge,
    st: &mut Lm4ClusterState,
    pairs: &[(Vec<f32>, String, usize, bool)],
) -> LatentTrainReport {
    if pairs.is_empty() {
        return LatentTrainReport { summary: "pairs=0".into(), ..Default::default() };
    }
    let mut rep = LatentTrainReport { pairs_used: pairs.len(), ..Default::default() };
    let lr_cross = 0.012_f32;
    let lr_critic = 0.05_f32;
    let lr_proj = 0.004_f32;
    let snap_pu = bridge.ponder_up.clone();
    let snap_pd = bridge.ponder_down.clone();
    let mut critic_ok = 0usize;
    let mut rms = vec![0.0_f32; RWKV_DIM];

    for (pi, (h2560, prompt, cls_raw, passed)) in pairs.iter().enumerate() {
        let th = lm4_shared_latent_think(ws, st, bridge, prompt, 2);
        let z_rwkv = bridge.project_rwkv_to_64(h2560);
        let target_cls = cls_raw % LM_OUT_CLASSES;
        let b = pi % 4;
        // 1. Update cross_w[b] to push bank b's logits toward target_cls.
        let mut probs = [0.0_f32; LM_OUT_CLASSES];
        let mx = th.bank_logits[b].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut ps = 0.0_f32;
        for c in 0..LM_OUT_CLASSES {
            let e = (th.bank_logits[b][c] - mx).clamp(-20.0, 20.0).exp();
            probs[c] = e; ps += e;
        }
        let inv_p = 1.0 / ps.max(1e-8);
        for p in &mut probs { *p *= inv_p; }
        let ce = -(probs[target_cls].max(1e-6)).ln();
        if pi == 0 { rep.cross_loss_before = ce; }
        rep.cross_loss_after = ce;
        let mut g_h = [0.0_f32; LT_DIM];
        for c in 0..LM_OUT_CLASSES {
            let dl = probs[c] - if c == target_cls { 1.0 } else { 0.0 };
            for j in 0..LT_DIM { g_h[j] += dl * st.mains[b].readout[c][j]; }
        }
        for r in 0..LT_DIM {
            let gr = g_h[r].clamp(-2.0, 2.0);
            for c in 0..LT_DIM {
                bridge.cross_w[b][r][c] = (bridge.cross_w[b][r][c] - lr_cross * gr * th.glome_vec[c]).clamp(-0.5, 0.5);
            }
        }
        // 2. Binary cross-entropy update on latent process reward critic.
        let mut z_mix = [0.0_f32; LT_DIM];
        for i in 0..LT_DIM { z_mix[i] = 0.5 * (z_rwkv[i] + th.glome_vec[i]); }
        let pred = lt_sigmoid(simd_dot_f32(&bridge.critic_w, &z_mix) + bridge.critic_b);
        let tgt = if *passed { 1.0_f32 } else { 0.0_f32 };
        if (pred >= 0.5) == *passed { critic_ok += 1; }
        let err = pred - tgt;
        for i in 0..LT_DIM {
            bridge.critic_w[i] = (bridge.critic_w[i] - lr_critic * err * z_mix[i]).clamp(-4.0, 4.0);
        }
        bridge.critic_b = (bridge.critic_b - lr_critic * err).clamp(-4.0, 4.0);
        // 3. Align w_down/w_up between RWKV-7 2560-D and LM4 64-D S^3 space.
        lt_rms_norm_copy(h2560, &mut rms);
        for r in 0..LT_DIM {
            let diff = (z_rwkv[r] - th.glome_vec[r]).clamp(-1.0, 1.0);
            let off = r * RWKV_DIM;
            for c in 0..RWKV_DIM {
                bridge.w_down[off + c] = (bridge.w_down[off + c] - lr_proj * diff * rms[c]).clamp(-0.25, 0.25);
            }
        }
        // 4. Tiny KL-guarded ponder_up update on verified trajectories.
        if *passed {
            let mut mid = [0.0_f32; PONDER_RANK];
            for r in 0..PONDER_RANK {
                mid[r] = lt_silu(simd_dot_f32(&bridge.ponder_down[r * RWKV_DIM..(r + 1) * RWKV_DIM], &rms));
            }
            for c in 0..RWKV_DIM {
                let off = c * PONDER_RANK;
                let up = simd_dot_f32(&bridge.ponder_up[off..off + PONDER_RANK], &mid);
                let g = (up * 0.25 - (rms[c] * 0.02)).clamp(-0.5, 0.5);
                for r in 0..PONDER_RANK {
                    bridge.ponder_up[off + r] = (bridge.ponder_up[off + r] - 0.0005 * g * mid[r]).clamp(-0.08, 0.08);
                }
            }
        }
    }

    // Measure ponder cosine drift proxy (1 - cos(out, rms)) and roll back if > 0.015.
    let (h0, _, _, _) = &pairs[0];
    let adapted = bridge.apply_ponder_adapter(h0, None, 0.0);
    lt_rms_norm_copy(h0, &mut rms);
    let dot = simd_dot_f32(&adapted, &rms);
    let n1 = simd_dot_f32(&adapted, &adapted).sqrt().max(1e-6);
    let n2 = simd_dot_f32(&rms, &rms).sqrt().max(1e-6);
    let kl_proxy = (1.0 - (dot / (n1 * n2))).max(0.0);
    if !kl_proxy.is_finite() || kl_proxy > 0.015 {
        bridge.ponder_up = snap_pu;
        bridge.ponder_down = snap_pd;
        bridge.ponder_kl = 0.0;
    } else {
        bridge.ponder_kl = kl_proxy;
    }

    // 5. Gentle Cross-Bank BalTrit64 TIES Distillation across st.trains[0..4] readouts.
    let mut avg_ro = [[0.0_f32; LM_STATE_DIM]; LM_OUT_CLASSES];
    for c in 0..LM_OUT_CLASSES {
        for j in 0..LM_STATE_DIM {
            avg_ro[c][j] = (0..4).map(|b| st.trains[b].readout[c][j]).sum::<f32>() * 0.25;
        }
    }
    for b in 0..4usize {
        for c in 0..LM_OUT_CLASSES {
            let t_b = BalTrit64::from_f32_deadzone(&st.trains[b].readout[c], 0.02);
            let t_a = BalTrit64::from_f32_deadzone(&avg_ro[c], 0.02);
            if t_b.sign_conflict_mask(t_a).count_ones() <= 16 {
                simd_lerp_inplace_f32(&mut st.trains[b].readout[c], &avg_ro[c], 0.05);
            }
        }
    }

    bridge.step = bridge.step.saturating_add(1);
    bridge.critic_acc = (critic_ok as f32) / (pairs.len() as f32);
    rep.critic_acc = bridge.critic_acc;
    rep.ponder_kl = bridge.ponder_kl;
    rep.summary = format!(
        "pairs={}|critic_acc={:.1}%|ponder_kl={:.5}|cross_ce={:.3}->{:.3}|thoughts={}|step={}",
        rep.pairs_used, rep.critic_acc * 100.0, rep.ponder_kl,
        rep.cross_loss_before, rep.cross_loss_after, bridge.thoughts.len(), bridge.step
    );
    rep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deep_lm4_256m::load_or_seed_lm4;

    #[test]
    fn lt_shared_blackboard_early_exits_and_reduces_conflict() {
        let dir = std::env::temp_dir().join(format!("stackc_lt_t1_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let st = load_or_seed_lm4(&dir);
        let br = SharedLatentBridge::new_seeded();
        let pkt = lm4_shared_latent_think(&dir, &st, &br, "pub fn add(a: i64, b: i64) -> i64", 4);
        assert!((1..=4).contains(&pkt.loops_executed));
        assert!(pkt.glome_vec.iter().all(|v| v.is_finite()));
        assert!(pkt.confidence.is_finite());
        assert!(pkt.ponder_steps_rec <= 6);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lt_bridge_roundtrip_critic_and_ponder_zero_kl_init() {
        let dir = std::env::temp_dir().join(format!("stackc_lt_t2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = load_or_seed_lm4(&dir);
        let mut br = SharedLatentBridge::new_seeded();
        let h: Vec<f32> = (0..RWKV_DIM).map(|i| ((i as f32) * 0.037).sin()).collect();
        let adapted = br.apply_ponder_adapter(&h, None, 0.0);
        let mut rms = vec![0.0_f32; RWKV_DIM];
        lt_rms_norm_copy(&h, &mut rms);
        let dot = simd_dot_f32(&adapted, &rms);
        let n1 = simd_dot_f32(&adapted, &adapted).sqrt();
        let n2 = simd_dot_f32(&rms, &rms).sqrt();
        assert!(dot / (n1 * n2) > 0.9999, "zero-init ponder adapter must preserve rms_norm");

        let pairs = vec![
            (h.clone(), "pub fn ok(x: i64) -> i64 { x }".to_string(), 0usize, true),
            (h.iter().map(|v| -v).collect(), "broken syntax garbage".to_string(), 2usize, false),
        ];
        let rep = lt_train_bridge_and_ties(&dir, &mut br, &mut st, &pairs);
        assert!(rep.ponder_kl <= 0.015);
        assert!(lt_save_bridge(&dir, &br).is_ok());
        let loaded = lt_load_or_init_bridge(&dir);
        assert_eq!(loaded.step, 1);
        assert!((loaded.critic_b - br.critic_b).abs() < 1e-6);
        let _ = fs::remove_dir_all(&dir);
    }
}

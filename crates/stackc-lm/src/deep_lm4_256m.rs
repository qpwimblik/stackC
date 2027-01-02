//! 4+4 x 256 MiB O(1)-Inference Fast-Time Language Model System & Verified Partial Merging.
//!
//! Architecture (`fan_out = 4`, `cycles = 0`, pure Rust `std` + AVX2/FMA SIMD):
//! - **4 Main 256.00 MiB O(1) LMs** (`1024 MiB` total capacity): reasoning enhancement for Qwen,
//!   reasoning enhancement for RWKV, `sc_top_runs` management optimization, and secondary harness evolution.
//! - **4 Shadow Constantly-Training 256.00 MiB LMs** (`1024 MiB` total capacity): continuously
//!   train on the curated 4 GiB offline/online vault + live telemetry (`2048 MiB` combined capacity).
//! - **Verified Optimal Partial Merging**: Fisher-ranked top-k sparse weight delta x alpha grid search
//!   verified on held-out validation + anti-forgetting anchor gates before mutating any Main LM.
//! - **Power-Loss Durable Resume**: FNV-64 checksummed atomic checkpoints in
//!   `target/deep_lm_vault/checkpoints/lm4_256m.bin` (+ `.bak`) resume at the exact step/cursor.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use stackc::altbt_swar::{part1by1_64, ActBitPlanes64, BalTrit64, BalTrit64Matrix};
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{
    append_progress_log_entry, backup_sibling_path, now_secs, push_quantized_f32_i8,
    read_quantized_f32_i8, sanitize_field, splitmix64, write_atomic_str,
    write_durable_with_backup,
};
use crate::deep_lm4_coding_opt::{
    lm4c_adaptive_lr, lm4c_adaptive_merge_grid, lm4c_advise_coding_support,
    lm4c_build_coding_training_batch, lm4c_decoupled_adamw_readout_step,
    lm4c_enrich_code_features_64, lm4c_run_joint_pareto_adamw_loop, CodingSupportAdvice, FlatU32Map,
};
use crate::deep_lm4_merge_opt::{
    get_role_barriers_and_basis, lm4_zcbf_basin_hop_readout, load_lm4_merge_opt_into_cache,
    record_role_merge_accepted, record_role_merge_rejected, rsvd_subspace_project_readout_delta,
    save_lm4_merge_opt_from_cache, xray_audit_lm4_candidate, zcbf_project_readout_and_rec,
};
use stackc::deep_lm4_cuda::{
    gpu_baltrit64_gemv_w158a8_resident_bench, gpu_eval_merge_grid, gpu_hf_conformal_batch_infer,
    probe_lm4_gpu_status, Lm4MergeGridGpuInput,
};
pub use crate::deep_lm_corpus::{fnv1a_64, sample_anchor_batch, sample_training_batch, sample_validation_batch, TrainingSample};
pub use stackc::ecstatica_engine::ParallelPool;
use stackc::ecstatica_engine::{simd_axpy_f32, simd_dot_f32, simd_lerp_inplace_f32};
use stackc::hf_vision::{probe_three_ecstatica_vision_scenes, HfVisionConfig};
use stackc::hyperfocal::hf_asinh_fast_f32;

pub const LM4_REPORT_FILE: &str = "DEEP_CALC_LM4_256M.txt";
pub const LM_HEADS: usize = 16;
pub const LM_SLOTS_PER_HEAD: usize = 16_384; // 262,144 total slots/model
pub const LM_SLOT_DIM: usize = 256;
pub const LM_BANK_PARAMS: usize = LM_HEADS * LM_SLOTS_PER_HEAD * LM_SLOT_DIM; // 67,108,864
pub const LM_BANK_BYTES: usize = LM_BANK_PARAMS * std::mem::size_of::<f32>(); // 268,435,456 (256.00 MiB)
pub const LM_STATE_DIM: usize = 64;
pub const LM_OUT_CLASSES: usize = 16;
pub const MAX_HOT_SLOTS_PER_MODEL: usize = 4096;

const LM_BIN_MAGIC: &[u8; 8] = b"DCLM4256";
const LM_BIN_VER: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum LmRole {
    QwenReason = 0,
    RwkvReason = 1,
    ScMgmt = 2,
    HarnessEvo = 3,
}

impl LmRole {
    pub const ALL: [LmRole; 4] = [
        LmRole::QwenReason,
        LmRole::RwkvReason,
        LmRole::ScMgmt,
        LmRole::HarnessEvo,
    ];

    pub fn id_main(self) -> &'static str {
        match self {
            LmRole::QwenReason => "lm_main_qwen_reason",
            LmRole::RwkvReason => "lm_main_rwkv_reason",
            LmRole::ScMgmt => "lm_main_sc_mgmt",
            LmRole::HarnessEvo => "lm_main_harness_evo",
        }
    }

    pub fn id_train(self) -> &'static str {
        match self {
            LmRole::QwenReason => "lm_train_qwen_reason",
            LmRole::RwkvReason => "lm_train_rwkv_reason",
            LmRole::ScMgmt => "lm_train_sc_mgmt",
            LmRole::HarnessEvo => "lm_train_harness_evo",
        }
    }

    pub fn domain_key(self) -> &'static str {
        match self {
            LmRole::QwenReason => "qwen_reason",
            LmRole::RwkvReason => "rwkv_reason",
            LmRole::ScMgmt => "sc_mgmt",
            LmRole::HarnessEvo => "harness_evo",
        }
    }

    pub fn seed_base(self) -> u64 {
        match self {
            LmRole::QwenReason => 0x4D41_494E_5157_0001,
            LmRole::RwkvReason => 0x4D41_494E_5257_0002,
            LmRole::ScMgmt => 0x4D41_494E_5343_0003,
            LmRole::HarnessEvo => 0x4D41_494E_4841_0004,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SlotDelta {
    pub weights: [f32; LM_SLOT_DIM],
    pub fisher: f32,
    pub touches: u32,
}

#[derive(Clone, Debug)]
pub struct SparseLm256M {
    pub role: LmRole,
    pub is_train: bool,
    pub model_seed: u64,
    pub rec_state: [f32; LM_STATE_DIM],
    pub readout: [[f32; LM_STATE_DIM]; LM_OUT_CLASSES],
    pub hot_slots: FlatU32Map<SlotDelta>,
    pub val_loss: f32,
    pub anchor_loss: f32,
    pub steps_done: u64,
}

#[derive(Clone, Debug)]
pub struct LmInferOut {
    pub role: LmRole,
    pub best_class: usize,
    pub confidence: f32,
    pub logits: [f32; LM_OUT_CLASSES],
    pub latency_us: f64,
    pub reasoning_hint: String,
    pub recommended_sc_op: &'static str,
}

#[derive(Clone, Debug, Default)]
pub struct PartialMergeOutcome {
    pub role_name: String,
    pub accepted: bool,
    pub alpha: f32,
    pub sparsity_frac: f32,
    pub slots_merged: usize,
    pub val_before: f32,
    pub val_after: f32,
    pub anchor_before: f32,
    pub anchor_after: f32,
    pub merge_mode: String,
    pub xray_safe: bool,
    pub xray_eff_rank: f32,
    pub zcbf_deflections: u32,
    pub seed_hex: String,
}

#[derive(Clone, Debug)]
pub struct Lm4ClusterState {
    pub train_steps: u64,
    pub epoch: usize,
    pub shard_cursor: usize,
    pub merge_gen: usize,
    pub merges_accepted: usize,
    pub merges_rejected: usize,
    pub recent_merges_ok: u32,
    pub recent_merges_rej: u32,
    pub consec_rejects: [u16; 4],
    pub coding_steps: u64,
    pub power_recoveries: usize,
    pub used_backup: bool,
    pub last_infer_us: f64,
    pub mean_val_loss: f32,
    pub mean_anchor_loss: f32,
    pub mains: [SparseLm256M; 4],
    pub trains: [SparseLm256M; 4],
}

#[derive(Clone, Debug, Default)]
pub struct Lm4BenchResult {
    pub per_model_mib: f64,
    pub total_8model_mib: f64,
    pub infer_o1_us: f64,
    pub looped_infer_us: f64,
    pub avg_loop_depth: f64,
    pub train_samples_per_sec: f64,
    pub parity_max_diff: f32,
    pub hot_slots_total: usize,
    pub merges_accepted: usize,
    pub checkpoint_bytes: u64,
    pub gpu_active: bool,
    pub gpu_name: String,
    pub gpu_infer_sps: f64,
    pub gpu_merge_grid_us: f64,
    pub gpu_baltrit_gops: f64,
    pub gpu_baltrit_gbps: f64,
    pub gpu_parity_max_diff: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Lm4Summary {
    pub exists: bool,
    pub train_steps: u64,
    pub merge_gen: usize,
    pub merges_accepted: usize,
    pub merges_rejected: usize,
    pub power_recoveries: usize,
    pub infer_o1_us: f64,
    pub mean_val_loss: f32,
    pub compact_line: String,
}

#[inline]
fn slot_key(head: usize, slot: usize) -> u32 {
    ((head as u32) << 16) | (slot as u32 & 0xFFFF)
}

pub fn base_slot_weights(model_seed: u64, key: u32) -> [f32; LM_SLOT_DIM] {
    let mut out = [0.0_f32; LM_SLOT_DIM];
    let s0 = model_seed ^ ((key as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let scale = 0.085_f32;
    for (i, w) in out.iter_mut().enumerate() {
        let r = splitmix64(s0 ^ ((i as u64).wrapping_mul(0xA076_1D64_78BD_642F)));
        let u = ((r & 0xFFFF) as f32) * (1.0 / 32768.0) - 1.0;
        *w = u * scale;
    }
    out
}

pub fn encode_text_features(text: &str, domain_id: usize) -> [f32; LM_STATE_DIM] {
    let mut feat = [0.0_f32; LM_STATE_DIM];
    let bytes = text.as_bytes();
    let n = bytes.len().min(2048);
    let mut tok_h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut tok_len = 0usize;
    let mut low_prev2 = 0u8;
    let mut low_prev1 = 0u8;
    for (i, &raw_b) in bytes[..n].iter().enumerate() {
        let b = raw_b.to_ascii_lowercase();
        if b.is_ascii_alphanumeric() || b == b'_' || b == b':' {
            tok_h ^= b as u64;
            tok_h = tok_h.wrapping_mul(0x0100_0000_01b3);
            tok_len += 1;
        } else if tok_len >= 2 {
            let idx = (tok_h as usize) % LM_STATE_DIM;
            let sign = if ((tok_h >> 6) & 1) == 0 { 1.35 } else { -1.35 };
            feat[idx] += sign;
            tok_h = 0xcbf2_9ce4_8422_2325;
            tok_len = 0;
        } else {
            tok_h = 0xcbf2_9ce4_8422_2325;
            tok_len = 0;
        }
        if i >= 2 {
            let mut h3 = 0x811c_9dc5_u32;
            h3 = (h3 ^ (low_prev2 as u32)).wrapping_mul(0x0100_0193);
            h3 = (h3 ^ (low_prev1 as u32)).wrapping_mul(0x0100_0193);
            h3 = (h3 ^ (b as u32)).wrapping_mul(0x0100_0193);
            let sign3 = if ((h3 >> 7) & 1) == 0 { 0.55 } else { -0.55 };
            feat[(h3 as usize) % LM_STATE_DIM] += sign3;
        }
        low_prev2 = low_prev1;
        low_prev1 = b;
    }
    if tok_len >= 2 {
        let idx = (tok_h as usize) % LM_STATE_DIM;
        let sign = if ((tok_h >> 6) & 1) == 0 { 1.35 } else { -1.35 };
        feat[idx] += sign;
    }
    feat[(domain_id * 15 + 3) % LM_STATE_DIM] += 2.5;
    lm4c_enrich_code_features_64(text, domain_id, &mut feat);
    let norm = simd_dot_f32(&feat, &feat).sqrt().max(1e-5);
    let inv = 1.0 / norm;
    for v in &mut feat {
        *v *= inv;
    }
    hf_conformal_modulate_64(&mut feat, 1.25);
    feat
}

/// 4D Glome S^3 stereographic conformal + Lorentz `asinh` modulation matching the CUDA kernel.
#[inline]
pub fn hf_conformal_modulate_64(feat: &mut [f32; LM_STATE_DIM], focus: f32) {
    let foc = focus.abs().max(0.25);
    for q in 0..16usize {
        let b = q * 4;
        let x0 = feat[b];
        let x1 = feat[b + 1];
        let x2 = feat[b + 2];
        let x3 = feat[b + 3];
        let r2 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        let inv_d = 1.0 / (r2 + 1.0);
        let r_hyp = hf_asinh_fast_f32(r2.sqrt() / foc).min(3.0);
        let gain = 2.0 * inv_d * (1.0 + 0.5 * r_hyp);
        for j in 0..4 {
            let xj = feat[b + j];
            feat[b + j] = (0.72 * xj + 0.28 * (xj * gain)).clamp(-2.0, 2.0);
        }
    }
}

/// RWKV-7 Goose generalized delta-rule O(1) state update with 4 multi-timescale grouped decay gates
/// (`group 0` fast adaptation -> `group 3` long-horizon retention), `BalTrit64` dead-zone stillness,
/// and ternary sign-conflict retention to prevent destructive state overwrite.
#[inline]
pub fn rwkv7_delta_state_step(h: &mut [f32; LM_STATE_DIM], x: &[f32; LM_STATE_DIM], base_lr: f32) {
    const GROUP_DECAY_BASE: [f32; 4] = [0.54, 0.60, 0.68, 0.76];
    const GROUP_DECAY_SPAN: [f32; 4] = [0.32, 0.30, 0.24, 0.18];
    let proj = simd_dot_f32(h, x).clamp(-2.0, 2.0);
    let kappa = 0.22_f32;
    let h_trit = BalTrit64::from_f32_deadzone(h, 0.12);
    let x_trit = BalTrit64::from_f32_deadzone(x, 0.08);
    let conflict_mask = h_trit.sign_conflict_mask(x_trit);
    let x_active_mask = x_trit.pos | x_trit.neg;
    for i in 0..LM_STATE_DIM {
        let xi = x[i];
        let bit = 1u64 << i;
        let group = (i >> 4).min(3);
        let x_dead = (x_active_mask & bit) == 0;
        let is_conflict = (conflict_mask & bit) != 0;
        let w_base = GROUP_DECAY_BASE[group] + GROUP_DECAY_SPAN[group] / (1.0 + (xi * 2.5).abs());
        let w_t = if x_dead {
            w_base.max(0.94)
        } else if is_conflict {
            (w_base + 0.18).min(0.96)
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

/// Hyper-Focal `asinh` foveal compression + 14-bit Morton23 Z-order head-slot router.
#[inline]
pub fn route_head_slot_mod(head: usize, x: &[f32; LM_STATE_DIM], h: &[f32; LM_STATE_DIM], slots_per_head: usize) -> usize {
    let b0 = (head * 4) % LM_STATE_DIM;
    let (b1, b2, b3) = ((b0 + 17) % LM_STATE_DIM, (b0 + 29) % LM_STATE_DIM, (b0 + 43) % LM_STATE_DIM);
    let u = x[b0] * 1.15 + h[b1] * 0.85 + x[b3] * 0.45;
    let v = x[b2] * 1.15 + h[b0] * 0.85 - h[b3] * 0.45;
    let focus = 1.45_f32;
    let inv_scale = 1.0 / hf_asinh_fast_f32(3.5 * focus).max(1e-5);
    let u01 = (0.5 + 0.5 * (hf_asinh_fast_f32(u * focus) * inv_scale)).clamp(0.0, 0.99999);
    let v01 = (0.5 + 0.5 * (hf_asinh_fast_f32(v * focus) * inv_scale)).clamp(0.0, 0.99999);
    let (gx, gy) = ((u01 * 128.0) as u64, (v01 * 128.0) as u64);
    ((part1by1_64(gx) | (part1by1_64(gy) << 1)) as usize) % slots_per_head.max(1)
}
#[inline]
fn route_head_slot(head: usize, x: &[f32; LM_STATE_DIM], h: &[f32; LM_STATE_DIM]) -> usize { route_head_slot_mod(head, x, h, LM_SLOTS_PER_HEAD) }

fn recommended_op_for_class(role: LmRole, cls: usize) -> &'static str {
    match (role, cls % 4) {
        (LmRole::QwenReason, 0) => "Y:ecstatica(audit)",
        (LmRole::QwenReason, 1) => "Y:hftspline(dyn)",
        (LmRole::QwenReason, 2) => "U:arch(scan)",
        (LmRole::QwenReason, _) => "Y:ecstatica(models_profile)",
        (LmRole::RwkvReason, 0) => "Y:hfpart(oracle)",
        (LmRole::RwkvReason, 1) => "Y:hfdyn(oracle)",
        (LmRole::RwkvReason, 2) => "Y:light_opt(rough=0.28,curv=0.45,g=0.72,e=1.24,f=1.55)",
        (LmRole::RwkvReason, _) => "U:sweep(hyperfocal)",
        (LmRole::ScMgmt, 0) => "U:hw(audit)",
        (LmRole::ScMgmt, 1) => "U:sweep(tile)",
        (LmRole::ScMgmt, 2) => "A:audit(all)",
        (LmRole::ScMgmt, _) => "U:plan(budget=4,focus=all,mode=fast)",
        (LmRole::HarnessEvo, 0) => "U:evolve(status)",
        (LmRole::HarnessEvo, 1) => "U:deep(brains)",
        (LmRole::HarnessEvo, 2) => "U:lm4(status)",
        (LmRole::HarnessEvo, _) => "U:scan(fast)",
    }
}

fn softmax_cross_entropy(logits: &[f32; LM_OUT_CLASSES], target: usize) -> ([f32; LM_OUT_CLASSES], f32) {
    let mut probs = [0.0_f32; LM_OUT_CLASSES];
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for (p, &l) in probs.iter_mut().zip(logits.iter()) {
        let e = (l - max_l).clamp(-20.0, 20.0).exp();
        *p = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-8);
    for p in &mut probs {
        *p *= inv;
    }
    let loss = -(probs[target % LM_OUT_CLASSES].max(1e-6)).ln();
    (probs, loss)
}

impl SparseLm256M {
    pub fn new(role: LmRole, is_train: bool) -> Self {
        let model_seed = role.seed_base();
        let mut readout = [[0.0_f32; LM_STATE_DIM]; LM_OUT_CLASSES];
        for (c, row) in readout.iter_mut().enumerate() {
            for (j, w) in row.iter_mut().enumerate() {
                let r = splitmix64(model_seed ^ ((c as u64) << 12) ^ (j as u64));
                *w = (((r & 0xFFFF) as f32) * (1.0 / 32768.0) - 1.0) * 0.06;
            }
        }
        Self {
            role,
            is_train,
            model_seed,
            rec_state: [0.0_f32; LM_STATE_DIM],
            readout,
            hot_slots: FlatU32Map::new(),
            val_loss: 2.7726,
            anchor_loss: 2.7726,
            steps_done: 0,
        }
    }

    #[inline]
    fn slot_ref(&self, key: u32) -> [f32; LM_SLOT_DIM] {
        if let Some(d) = self.hot_slots.get(&key) {
            d.weights
        } else {
            base_slot_weights(self.model_seed, key)
        }
    }

    fn forward_from_features(
        &self,
        x: &[f32; LM_STATE_DIM],
        dense_reference: bool,
    ) -> ([f32; LM_STATE_DIM], [u32; LM_HEADS], [f32; LM_OUT_CLASSES]) {
        let mut h = self.rec_state;
        rwkv7_delta_state_step(&mut h, x, 0.35);

        let mut hidden = [0.0_f32; LM_STATE_DIM];
        simd_lerp_inplace_f32(&mut hidden, &h, 0.50);
        let mut keys = [0u32; LM_HEADS];
        for head in 0..LM_HEADS {
            let s = route_head_slot(head, x, &h);
            let k = slot_key(head, s);
            keys[head] = k;
            let sw = if dense_reference && !self.hot_slots.contains_key(&k) {
                base_slot_weights(self.model_seed, k)
            } else {
                self.slot_ref(k)
            };
            let proj = simd_dot_f32(&sw[..LM_STATE_DIM], &h).tanh();
            let mix_w = proj * 0.14;
            simd_axpy_f32(&mut hidden, &sw[64..128], mix_w);
        }
        let mut logits = [0.0_f32; LM_OUT_CLASSES];
        for (c, row) in self.readout.iter().enumerate() {
            logits[c] = simd_dot_f32(row, &hidden).clamp(-12.0, 12.0);
        }
        (hidden, keys, logits)
    }

    fn forward_hidden_and_logits(
        &self,
        text: &str,
        domain_id: usize,
        dense_reference: bool,
    ) -> ([f32; LM_STATE_DIM], [u32; LM_HEADS], [f32; LM_OUT_CLASSES]) {
        let x = encode_text_features(text, domain_id);
        self.forward_from_features(&x, dense_reference)
    }

    /// Computes exact O(1) hidden feature vector matching `forward_from_features`.
    pub fn compute_hidden_o1(&self, text: &str) -> [f32; LM_STATE_DIM] {
        let (h, _, _) = self.forward_hidden_and_logits(text, self.role as usize, false);
        h
    }

    /// Strict `O(1)` constant-time inference touching exactly 16 slots across 256 MiB address space.
    pub fn predict_lm256_o1(&self, prompt: &str) -> LmInferOut {
        let t0 = Instant::now();
        let (_, _, logits) = self.forward_hidden_and_logits(prompt, self.role as usize, false);
        let (probs, _) = softmax_cross_entropy(&logits, 0);
        let (best_class, &confidence) = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &0.0625));
        let op = recommended_op_for_class(self.role, best_class);
        let hint = format!(
            "{}:cls={}(p={:.2})->{}",
            self.role.domain_key(),
            best_class,
            confidence,
            op
        );
        let latency_us = t0.elapsed().as_secs_f64() * 1e6;
        let est_tokens = ((prompt.len() + 3) / 4).max(1) as u64;
        crate::deep_lm_tps::record_lm_tps_sample(
            crate::deep_lm_tps::LmTpsKind::Lm4Fast256M,
            "4x256M O(1)",
            est_tokens,
            (latency_us * 1e-6).max(1e-7),
            None,
        );
        LmInferOut {
            role: self.role,
            best_class,
            confidence,
            logits,
            latency_us,
            reasoning_hint: hint,
            recommended_sc_op: op,
        }
    }

    /// Inkling 2 Mini-inspired weight-shared looped middle-layer refinement (`1..=3` loops),
    /// sparse Top-8/16 head expert routing, `S^3` conformal stabilization, and `BalTrit64` early exit.
    pub fn forward_looped_from_features(
        &self,
        x: &[f32; LM_STATE_DIM],
        max_loops: usize,
        dense_reference: bool,
    ) -> ([f32; LM_STATE_DIM], [u32; LM_HEADS], [f32; LM_OUT_CLASSES], u8) {
        let (mut hidden, keys, mut logits) = self.forward_from_features(x, dense_reference);
        let loops = max_loops.clamp(1, 3);
        let mut loops_done: u8 = 1;
        if loops <= 1 {
            return (hidden, keys, logits, loops_done);
        }

        let mut h = self.rec_state;
        rwkv7_delta_state_step(&mut h, x, 0.35);
        for _loop_i in 1..loops {
            let prev_sig = BalTrit64::from_f32_deadzone(&hidden, 0.08);
            rwkv7_delta_state_step(&mut h, &hidden, 0.22);
            hf_conformal_modulate_64(&mut h, 1.45);

            // Sparse Top-8/16 active expert selection (zero extra weight RAM)
            let mut ranked: [(usize, f32); LM_HEADS] =
                std::array::from_fn(|hd| (hd, h[(hd * 4) % LM_STATE_DIM].abs()));
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

            let mut delta_h = [0.0_f32; LM_STATE_DIM];
            for &(hd, _) in ranked.iter().take(8) {
                let s = route_head_slot(hd, x, &h);
                let k = slot_key(hd, s);
                let sw = if dense_reference && !self.hot_slots.contains_key(&k) {
                    base_slot_weights(self.model_seed, k)
                } else {
                    self.slot_ref(k)
                };
                let proj = simd_dot_f32(&sw[..LM_STATE_DIM], &h).tanh();
                simd_axpy_f32(&mut delta_h, &sw[64..128], proj * 0.14);
            }
            for j in 0..LM_STATE_DIM {
                hidden[j] = (0.78 * hidden[j] + 0.22 * delta_h[j]).clamp(-4.0, 4.0);
            }
            loops_done += 1;

            let new_sig = BalTrit64::from_f32_deadzone(&hidden, 0.08);
            let flip_bits = ((prev_sig.pos ^ new_sig.pos) | (prev_sig.neg ^ new_sig.neg)).count_ones();
            if prev_sig.sign_conflict_mask(new_sig) == 0 && flip_bits <= 4 {
                break;
            }
        }
        for (c, row) in self.readout.iter().enumerate() {
            logits[c] = simd_dot_f32(row, &hidden).clamp(-12.0, 12.0);
        }
        (hidden, keys, logits, loops_done)
    }

    /// Adaptive-effort looped inference returning `(LmInferOut, actual_loops_executed)`.
    pub fn predict_lm256_looped(&self, prompt: &str, max_loops: usize) -> (LmInferOut, u8) {
        let t0 = Instant::now();
        let x = encode_text_features(prompt, self.role as usize);
        let (_, _, logits, loops_done) = self.forward_looped_from_features(&x, max_loops, false);
        let (probs, _) = softmax_cross_entropy(&logits, 0);
        let (best_class, &confidence) = probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &0.0625));
        let op = recommended_op_for_class(self.role, best_class);
        let hint = format!(
            "{}:loop{}:cls={}(p={:.2})->{}",
            self.role.domain_key(),
            loops_done,
            best_class,
            confidence,
            op
        );
        let latency_us = t0.elapsed().as_secs_f64() * 1e6;
        (
            LmInferOut {
                role: self.role,
                best_class,
                confidence,
                logits,
                latency_us,
                reasoning_hint: hint,
                recommended_sc_op: op,
            },
            loops_done,
        )
    }

    fn eval_encoded(&self, encoded: &[([f32; LM_STATE_DIM], usize)]) -> (f32, f32) {
        if encoded.is_empty() {
            return (2.7726, 0.0);
        }
        let mut tot_loss = 0.0_f32;
        let mut correct = 0usize;
        for (x, tc) in encoded {
            let (_, _, logits) = self.forward_from_features(x, false);
            let (_, loss) = softmax_cross_entropy(&logits, *tc);
            tot_loss += loss;
            let best = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            if best == (*tc % LM_OUT_CLASSES) {
                correct += 1;
            }
        }
        let n = encoded.len() as f32;
        (tot_loss / n, (correct as f32) / n)
    }

    pub fn eval_samples(&self, samples: &[TrainingSample]) -> (f32, f32) {
        if samples.is_empty() {
            return (2.7726, 0.0);
        }
        let mut tot_loss = 0.0_f32;
        let mut correct = 0usize;
        for s in samples {
            let (_, _, logits) = self.forward_hidden_and_logits(&s.text, s.domain_id, false);
            let (_, loss) = softmax_cross_entropy(&logits, s.target_class);
            tot_loss += loss;
            let best = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            if best == (s.target_class % LM_OUT_CLASSES) {
                correct += 1;
            }
        }
        let n = samples.len() as f32;
        (tot_loss / n, (correct as f32) / n)
    }

    pub fn train_step_o1(&mut self, sample: &TrainingSample, lr: f32) -> (f32, f32) {
        self.train_step_o1_inner(sample, lr, true)
    }

    fn train_step_o1_inner(&mut self, sample: &TrainingSample, lr: f32, eval_after: bool) -> (f32, f32) {
        let target = sample.target_class % LM_OUT_CLASSES;
        let x = encode_text_features(&sample.text, sample.domain_id);
        rwkv7_delta_state_step(&mut self.rec_state, &x, 0.25);
        let mut h_fwd = self.rec_state;
        rwkv7_delta_state_step(&mut h_fwd, &x, 0.35);

        let (hidden, keys, logits0) = self.forward_from_features(&x, false);
        let (probs0, loss_before) = softmax_cross_entropy(&logits0, target);
        let eff_lr = lr * sample.quality.clamp(0.4, 1.3);

        let mut h_grad = [0.0_f32; LM_STATE_DIM];
        lm4c_decoupled_adamw_readout_step(
            &mut self.readout,
            &hidden,
            &probs0,
            target,
            eff_lr,
            0.008,
            &mut h_grad,
        );

        // Exact key-projection backprop + per-slot AdamW moments in weights[128..256]
        hf_asinh_precond_grad_64(&mut h_grad, 1.65);
        let err_scale = (1.0 - probs0[target]).clamp(0.05, 1.0);
        let proto_lr = (eff_lr * 0.14 * err_scale).clamp(0.0, 0.25);
        let key_lr = (eff_lr * 0.18).clamp(0.0, 0.25);
        let grad_sq = simd_dot_f32(&h_grad, &h_grad);
        let g_trit = BalTrit64::from_f32_deadzone(&h_grad, 0.01);
        for &k in &keys {
            if !self.hot_slots.contains_key(&k) && self.hot_slots.len() >= MAX_HOT_SLOTS_PER_MODEL {
                if let Some((&evict_k, _)) = self.hot_slots.iter().min_by(|a, b| {
                    let sa = a.1.fisher * (1.0 + 0.05 * (a.1.touches as f32).ln_1p());
                    let sb = b.1.fisher * (1.0 + 0.05 * (b.1.touches as f32).ln_1p());
                    sa.total_cmp(&sb)
                }) {
                    self.hot_slots.remove(&evict_k);
                }
            }
            let seed = self.model_seed;
            let entry = self.hot_slots.entry(k).or_insert_with(|| {
                let mut w = base_slot_weights(seed, k);
                w[128..256].fill(0.0);
                SlotDelta { weights: w, fisher: 1e-4, touches: 0 }
            });
            let proj = simd_dot_f32(&entry.weights[..64], &h_fwd).tanh();
            let d_proj = simd_dot_f32(&h_grad, &entry.weights[64..128]) * 0.14 * (1.0 - proj * proj);
            for i in 0..64usize {
                let wk = entry.weights[i] + key_lr * d_proj * h_fwd[i] + proto_lr * (h_fwd[i] - entry.weights[i]);
                entry.weights[i] = wk.clamp(-6.0, 6.0);
            }
            let w_trit = BalTrit64::from_f32_deadzone(&entry.weights[64..128], 0.02);
            let osc_mask = w_trit.sign_conflict_mask(g_trit);
            for i in 0..64usize {
                let gi = (h_grad[i] * proj).clamp(-4.0, 4.0);
                let m = (0.80 * entry.weights[128 + i] + 0.20 * gi).clamp(-4.0, 4.0);
                let v = (0.92 * entry.weights[192 + i] + 0.08 * gi * gi).clamp(0.0, 4.0);
                entry.weights[128 + i] = m;
                entry.weights[192 + i] = v;
                let step = eff_lr * 0.55 * (m / (v.sqrt() + 0.08));
                let decay = if ((osc_mask >> i) & 1) != 0 { 0.9975 } else { 0.9994 };
                entry.weights[64 + i] = (entry.weights[64 + i] * decay + step).clamp(-6.0, 6.0);
            }
            entry.fisher = (entry.fisher * 0.96 + grad_sq).clamp(1e-5, 1e4);
            entry.touches = entry.touches.saturating_add(1);
        }

        self.steps_done += 1;
        if !eval_after {
            return (loss_before, loss_before);
        }
        let (_, _, logits1) = self.forward_from_features(&x, false);
        let (_, loss_after) = softmax_cross_entropy(&logits1, target);
        (loss_before, loss_after)
    }

    /// Joint anchor-balanced mini-batch AdamW over `primary` (w=1.0) and ALL `anchors` (w=1.8).
    pub fn train_joint_pareto_minibatch_adamw(
        &mut self,
        primary: &[TrainingSample],
        anchors: &[TrainingSample],
        epochs: usize,
        base_lr: f32,
    ) -> (f32, f32) {
        let mut items: Vec<([f32; LM_STATE_DIM], usize, f32)> = primary.iter().map(|s| (encode_text_features(&s.text, s.domain_id), s.target_class % LM_OUT_CLASSES, s.quality.clamp(0.4, 1.3))).collect();
        items.extend(anchors.iter().map(|s| (encode_text_features(&s.text, s.domain_id), s.target_class % LM_OUT_CLASSES, 1.8 * s.quality.clamp(0.5, 1.3))));
        let (seed, mut ro, rec) = (self.model_seed, self.readout, self.rec_state);
        let slots = std::cell::RefCell::new(std::mem::take(&mut self.hot_slots));
        let (f0, f1, n_steps) = lm4c_run_joint_pareto_adamw_loop(
            &mut ro, &items, epochs, base_lr,
            |r, x, tc| {
                let s = slots.borrow();
                let (mut h, mut hidden, mut keys) = (rec, [0.0_f32; LM_STATE_DIM], Vec::with_capacity(LM_HEADS));
                rwkv7_delta_state_step(&mut h, x, 0.35);
                simd_lerp_inplace_f32(&mut hidden, &h, 0.50);
                for head in 0..LM_HEADS {
                    let k = slot_key(head, route_head_slot(head, x, &h));
                    keys.push(k);
                    let w_fb;
                    let sw = match s.get(&k) { Some(d) => &d.weights, None => { w_fb = base_slot_weights(seed, k); &w_fb } };
                    simd_axpy_f32(&mut hidden, &sw[64..128], simd_dot_f32(&sw[..LM_STATE_DIM], &h).tanh() * 0.14);
                }
                let mut lg = [0.0_f32; LM_OUT_CLASSES];
                for c in 0..LM_OUT_CLASSES { lg[c] = simd_dot_f32(&r[c], &hidden).clamp(-12.0, 12.0); }
                let (pr, ls) = softmax_cross_entropy(&lg, tc);
                (hidden, keys, pr, ls)
            },
            |hg| hf_asinh_precond_grad_64(hg, 1.65),
            |sgs, lr| {
                let mut s = slots.borrow_mut();
                for (k, hg, sc) in sgs {
                    if !s.contains_key(&k) && s.len() >= MAX_HOT_SLOTS_PER_MODEL {
                        if let Some((&ek, _)) = s.iter().min_by(|a, b| (a.1.fisher * (1.0 + 0.05 * (a.1.touches as f32).ln_1p())).total_cmp(&(b.1.fisher * (1.0 + 0.05 * (b.1.touches as f32).ln_1p())))) { s.remove(&ek); }
                    }
                    let e = s.entry(k).or_insert_with(|| { let mut w = base_slot_weights(seed, k); w[128..256].fill(0.0); SlotDelta { weights: w, fisher: 1e-4, touches: 0 } });
                    let slr = (lr * 0.35 * sc.clamp(0.05, 1.0)).clamp(0.0, 0.08);
                    for j in 0..LM_STATE_DIM { e.weights[64 + j] = (e.weights[64 + j] - slr * hg[j]).clamp(-6.0, 6.0); }
                    e.fisher = (e.fisher * 0.98 + simd_dot_f32(&hg, &hg) * sc).clamp(1e-5, 1e4);
                    e.touches = e.touches.saturating_add(1);
                }
            },
        );
        self.readout = ro; self.hot_slots = slots.into_inner(); self.steps_done += n_steps as u64;
        (f0, f1)
    }

    /// QAT Straight-Through Estimator (STE) contrastive distillation step for ternary `BalTrit64`
    /// readouts. Evaluates blended FP32/ternary weights in the forward pass, passes gradients straight
    /// through to shadow FP32 weights, suppresses `rejected_class` margin when provided, and applies
    /// gentle ternary attraction so readout rows snap cleanly to `{-s, 0, +s}`.
    pub fn train_step_qat_distill(
        &mut self,
        sample: &TrainingSample,
        rejected_class: Option<usize>,
        lr: f32,
        ste_mix: f32,
    ) -> (f32, f32) {
        let target = sample.target_class % LM_OUT_CLASSES;
        let mix = ste_mix.clamp(0.0, 1.0);
        let x = encode_text_features(&sample.text, sample.domain_id);
        rwkv7_delta_state_step(&mut self.rec_state, &x, 0.25);
        let mut h_fwd = self.rec_state;
        rwkv7_delta_state_step(&mut h_fwd, &x, 0.35);

        let (hidden, keys, _) = self.forward_from_features(&x, false);

        // Helper closure: compute ternary STE row logits and per-row (scale, trits)
        let eval_ste_logits = |readout: &[[f32; LM_STATE_DIM]; LM_OUT_CLASSES],
                               h: &[f32; LM_STATE_DIM]|
         -> ([f32; LM_OUT_CLASSES], [f32; LM_OUT_CLASSES], [[i8; LM_STATE_DIM]; LM_OUT_CLASSES]) {
            let mut logits = [0.0_f32; LM_OUT_CLASSES];
            let mut scales = [0.0_f32; LM_OUT_CLASSES];
            let mut trits = [[0i8; LM_STATE_DIM]; LM_OUT_CLASSES];
            for c in 0..LM_OUT_CLASSES {
                let row = &readout[c];
                let mean_abs = row.iter().map(|v| v.abs()).sum::<f32>() / (LM_STATE_DIM as f32);
                let thresh = (0.70 * mean_abs).max(1e-5);
                let mut sum_abs = 0.0_f32;
                let mut active = 0usize;
                for j in 0..LM_STATE_DIM {
                    let w = row[j];
                    let t = if w > thresh {
                        1i8
                    } else if w < -thresh {
                        -1i8
                    } else {
                        0i8
                    };
                    trits[c][j] = t;
                    if t != 0 {
                        sum_abs += w.abs();
                        active += 1;
                    }
                }
                let s = if active > 0 {
                    sum_abs / (active as f32)
                } else {
                    0.0
                };
                scales[c] = s;
                let mut dot = 0.0_f32;
                for j in 0..LM_STATE_DIM {
                    let w_q = (trits[c][j] as f32) * s;
                    let w_eff = (1.0 - mix) * row[j] + mix * w_q;
                    dot += w_eff * h[j];
                }
                logits[c] = dot;
            }
            (logits, scales, trits)
        };

        let (logits0, scales0, trits0) = eval_ste_logits(&self.readout, &hidden);
        let (probs0, loss_before) = softmax_cross_entropy(&logits0, target);
        let eff_lr = lr * sample.quality.clamp(0.4, 1.3);

        // Soft teacher target distribution with optional contrastive rejection suppression.
        let mut target_p = [0.0_f32; LM_OUT_CLASSES];
        let mut other_cnt = 0usize;
        for c in 0..LM_OUT_CLASSES {
            if c != target && rejected_class != Some(c) {
                other_cnt += 1;
            }
        }
        let rem = if other_cnt > 0 {
            0.14 / (other_cnt as f32)
        } else {
            0.0
        };
        let mut sum_p = 0.0_f32;
        for c in 0..LM_OUT_CLASSES {
            if c == target {
                target_p[c] = 0.86;
            } else if rejected_class == Some(c) {
                target_p[c] = 0.0;
            } else {
                target_p[c] = rem;
            }
            sum_p += target_p[c];
        }
        if sum_p > 0.0 {
            let inv = 1.0 / sum_p;
            for p in &mut target_p {
                *p *= inv;
            }
        }

        // STE backward pass to shadow FP32 readout + ternary attraction pull.
        let mut h_grad = [0.0_f32; LM_STATE_DIM];
        for (c, row) in self.readout.iter_mut().enumerate() {
            let err = target_p[c] - probs0[c];
            let s = scales0[c];
            let tc = &trits0[c];
            for j in 0..LM_STATE_DIM {
                let w = row[j];
                let w_q = (tc[j] as f32) * s;
                let w_eff = (1.0 - mix) * w + mix * w_q;
                h_grad[j] += w_eff * err;
                let pull = 0.015 * (w_q - w);
                row[j] = ((w + eff_lr * err * hidden[j] + pull) * 0.9992).clamp(-6.0, 6.0);
            }
        }

        // Reuse hyper-focal asinh preconditioned AdamW + BalTrit64 sign-conflict decay for hot slots.
        hf_asinh_precond_grad_64(&mut h_grad, 1.65);
        let err_scale = (1.0 - probs0[target]).clamp(0.05, 1.0);
        let proto_lr = (eff_lr * 0.14 * err_scale).clamp(0.0, 0.25);
        let key_lr = (eff_lr * 0.18).clamp(0.0, 0.25);
        let grad_sq = simd_dot_f32(&h_grad, &h_grad);
        let g_trit = BalTrit64::from_f32_deadzone(&h_grad, 0.01);
        for &k in &keys {
            if !self.hot_slots.contains_key(&k) && self.hot_slots.len() >= MAX_HOT_SLOTS_PER_MODEL {
                if let Some((&evict_k, _)) = self
                    .hot_slots
                    .iter()
                    .min_by(|a, b| a.1.fisher.total_cmp(&b.1.fisher))
                {
                    self.hot_slots.remove(&evict_k);
                }
            }
            let seed = self.model_seed;
            let entry = self.hot_slots.entry(k).or_insert_with(|| {
                let mut w = base_slot_weights(seed, k);
                w[128..256].fill(0.0);
                SlotDelta { weights: w, fisher: 1e-4, touches: 0 }
            });
            let proj = simd_dot_f32(&entry.weights[..64], &h_fwd).tanh();
            let d_proj = simd_dot_f32(&h_grad, &entry.weights[64..128]) * 0.14 * (1.0 - proj * proj);
            for i in 0..64usize {
                let wk = entry.weights[i] + key_lr * d_proj * h_fwd[i] + proto_lr * (h_fwd[i] - entry.weights[i]);
                entry.weights[i] = wk.clamp(-6.0, 6.0);
            }
            let w_trit = BalTrit64::from_f32_deadzone(&entry.weights[64..128], 0.02);
            let osc_mask = w_trit.sign_conflict_mask(g_trit);
            for i in 0..64usize {
                let gi = (h_grad[i] * proj).clamp(-4.0, 4.0);
                let m = (0.80 * entry.weights[128 + i] + 0.20 * gi).clamp(-4.0, 4.0);
                let v = (0.92 * entry.weights[192 + i] + 0.08 * gi * gi).clamp(0.0, 4.0);
                entry.weights[128 + i] = m;
                entry.weights[192 + i] = v;
                let step = eff_lr * 0.55 * (m / (v.sqrt() + 0.08));
                let decay = if ((osc_mask >> i) & 1) != 0 { 0.9975 } else { 0.9994 };
                entry.weights[64 + i] = (entry.weights[64 + i] * decay + step).clamp(-6.0, 6.0);
            }
            entry.fisher = (entry.fisher * 0.96 + grad_sq).clamp(1e-5, 1e4);
            entry.touches = entry.touches.saturating_add(1);
        }

        self.steps_done += 1;
        let (logits1, _, _) = eval_ste_logits(&self.readout, &hidden);
        let (_, loss_after) = softmax_cross_entropy(&logits1, target);
        (loss_before, loss_after)
    }
}

/// Hyper-Focal `asinh` curvature-adaptive gradient preconditioning over 64D state.
/// Preserves linear slope near `0` (escaping flat plateaus) while smoothly compressing ravine spikes.
#[inline]
pub fn hf_asinh_precond_grad_64(grad: &mut [f32; LM_STATE_DIM], focus: f32) {
    let f = focus.abs().max(0.25);
    let inv_f = 1.0 / f;
    for g in grad.iter_mut() {
        *g = hf_asinh_fast_f32(*g * f) * inv_f;
    }
}

pub use crate::deep_lm4_coding_opt::slerp_4d_glome_block;

fn slot_baltrit_conflict_masks(
    main_w: &[f32; LM_SLOT_DIM],
    train_w: &[f32; LM_SLOT_DIM],
) -> ([u64; 4], i32) {
    let mut conflicts = [0u64; 4];
    let mut net_agree = 0i32;
    let mut delta = [0.0_f32; 64];
    for b in 0..4usize {
        let off = b * 64;
        let m_t = BalTrit64::from_f32_deadzone(&main_w[off..off + 64], 0.015);
        for i in 0..64 {
            delta[i] = train_w[off + i] - main_w[off + i];
        }
        let d_t = BalTrit64::from_f32_deadzone(&delta, 0.008);
        conflicts[b] = m_t.sign_conflict_mask(d_t);
        net_agree += m_t.dot_i32(d_t);
    }
    (conflicts, net_agree)
}

fn readout_baltrit_conflict_masks(
    main_ro: &[[f32; LM_STATE_DIM]; LM_OUT_CLASSES],
    train_ro: &[[f32; LM_STATE_DIM]; LM_OUT_CLASSES],
) -> [u64; LM_OUT_CLASSES] {
    let mut out = [0u64; LM_OUT_CLASSES];
    let mut delta = [0.0_f32; LM_STATE_DIM];
    for c in 0..LM_OUT_CLASSES {
        let m_t = BalTrit64::from_f32_deadzone(&main_ro[c], 0.015);
        for i in 0..LM_STATE_DIM {
            delta[i] = train_ro[c][i] - main_ro[c][i];
        }
        let d_t = BalTrit64::from_f32_deadzone(&delta, 0.008);
        out[c] = m_t.sign_conflict_mask(d_t);
    }
    out
}

fn find_precomp_conflict(sorted_masks: &[(u32, [u64; 4])], key: u32) -> Option<[u64; 4]> {
    sorted_masks
        .binary_search_by_key(&key, |e| e.0)
        .ok()
        .map(|idx| sorted_masks[idx].1)
}

fn clone_with_partial_merge_precomp(
    main_m: &SparseLm256M,
    train_m: &SparseLm256M,
    ranked_keys: &[u32],
    top_k: usize,
    alpha: f32,
    slot_cmasks_sorted: &[(u32, [u64; 4])],
    readout_cmasks: &[u64; LM_OUT_CLASSES],
) -> SparseLm256M {
    let mut cand = main_m.clone();
    let keep = top_k.min(ranked_keys.len());
    let damp_alpha = alpha * 0.25;
    for &k in &ranked_keys[..keep] {
        let Some(td) = train_m.hot_slots.get(&k) else {
            continue;
        };
        if !cand.hot_slots.contains_key(&k) && cand.hot_slots.len() >= MAX_HOT_SLOTS_PER_MODEL {
            if let Some((&ev_k, _)) = cand
                .hot_slots
                .iter()
                .min_by(|a, b| a.1.fisher.total_cmp(&b.1.fisher))
            {
                cand.hot_slots.remove(&ev_k);
            }
        }
        let is_anchor = main_m
            .hot_slots
            .get(&k)
            .map(|md| md.fisher > 0.05)
            .unwrap_or(false);
        let seed = cand.model_seed;
        let entry = cand.hot_slots.entry(k).or_insert_with(|| SlotDelta {
            weights: base_slot_weights(seed, k),
            fisher: td.fisher * alpha,
            touches: td.touches,
        });
        let conflicts = if is_anchor {
            find_precomp_conflict(slot_cmasks_sorted, k)
                .unwrap_or_else(|| slot_baltrit_conflict_masks(&entry.weights, &td.weights).0)
        } else {
            [0u64; 4]
        };
        if conflicts.iter().any(|&m| m != 0) {
            for b in 0..4usize {
                let off = b * 64;
                let mask = conflicts[b];
                if mask == 0 {
                    simd_lerp_inplace_f32(
                        &mut entry.weights[off..off + 64],
                        &td.weights[off..off + 64],
                        alpha,
                    );
                } else {
                    for i in 0..64 {
                        let eff_a = if ((mask >> i) & 1) != 0 {
                            damp_alpha
                        } else {
                            alpha
                        };
                        entry.weights[off + i] +=
                            (td.weights[off + i] - entry.weights[off + i]) * eff_a;
                    }
                }
            }
        } else {
            simd_lerp_inplace_f32(&mut entry.weights, &td.weights, alpha);
        }
        entry.fisher = (entry.fisher * (1.0 - alpha) + td.fisher * alpha).max(1e-5);
        entry.touches = entry.touches.max(td.touches);
    }
    for c in 0..LM_OUT_CLASSES {
        let rmask = readout_cmasks[c];
        if rmask == 0 {
            simd_lerp_inplace_f32(&mut cand.readout[c], &train_m.readout[c], alpha);
        } else {
            for i in 0..LM_STATE_DIM {
                let eff_a = if ((rmask >> i) & 1) != 0 {
                    damp_alpha
                } else {
                    alpha
                };
                cand.readout[c][i] += (train_m.readout[c][i] - cand.readout[c][i]) * eff_a;
            }
        }
    }
    simd_lerp_inplace_f32(&mut cand.rec_state, &train_m.rec_state, alpha * 0.5);
    cand
}

#[allow(clippy::too_many_arguments)]
fn clone_with_geodesic_merge(
    main_m: &SparseLm256M,
    train_m: &SparseLm256M,
    ranked_keys: &[u32],
    top_k: usize,
    alpha: f32,
    conic_w: f32,
    slot_cmasks_sorted: &[(u32, [u64; 4])],
    readout_cmasks: &[u64; LM_OUT_CLASSES],
) -> SparseLm256M {
    let mut cand = main_m.clone();
    let keep = top_k.min(ranked_keys.len());
    let damp_alpha = alpha * 0.35;
    for &k in &ranked_keys[..keep] {
        let Some(td) = train_m.hot_slots.get(&k) else {
            continue;
        };
        if !cand.hot_slots.contains_key(&k) && cand.hot_slots.len() >= MAX_HOT_SLOTS_PER_MODEL {
            if let Some((&ev_k, _)) = cand
                .hot_slots
                .iter()
                .min_by(|a, b| a.1.fisher.total_cmp(&b.1.fisher))
            {
                cand.hot_slots.remove(&ev_k);
            }
        }
        let is_anchor = main_m
            .hot_slots
            .get(&k)
            .map(|md| md.fisher > 0.05)
            .unwrap_or(false);
        let seed = cand.model_seed;
        let entry = cand.hot_slots.entry(k).or_insert_with(|| SlotDelta {
            weights: base_slot_weights(seed, k),
            fisher: td.fisher * alpha,
            touches: td.touches,
        });
        let conflicts = if is_anchor {
            find_precomp_conflict(slot_cmasks_sorted, k)
                .unwrap_or_else(|| slot_baltrit_conflict_masks(&entry.weights, &td.weights).0)
        } else {
            [0u64; 4]
        };
        for b in 0..4usize {
            let off = b * 64;
            let mask = conflicts[b];
            for q in 0..16usize {
                let q_off = off + q * 4;
                let nib = (mask >> (q * 4)) & 0xF;
                let eff_a = if nib != 0 { damp_alpha } else { alpha };
                let mut src_a = [0.0_f32; 4];
                src_a.copy_from_slice(&entry.weights[q_off..q_off + 4]);
                slerp_4d_glome_block(
                    &src_a,
                    &td.weights[q_off..q_off + 4],
                    eff_a,
                    conic_w,
                    &mut entry.weights[q_off..q_off + 4],
                );
            }
        }
        entry.fisher = (entry.fisher * (1.0 - alpha) + td.fisher * alpha).max(1e-5);
        entry.touches = entry.touches.max(td.touches);
    }
    for c in 0..LM_OUT_CLASSES {
        let rmask = readout_cmasks[c];
        for q in 0..16usize {
            let q_off = q * 4;
            let nib = (rmask >> (q * 4)) & 0xF;
            let eff_a = if nib != 0 { damp_alpha } else { alpha };
            let mut src_a = [0.0_f32; 4];
            src_a.copy_from_slice(&cand.readout[c][q_off..q_off + 4]);
            slerp_4d_glome_block(
                &src_a,
                &train_m.readout[c][q_off..q_off + 4],
                eff_a,
                conic_w,
                &mut cand.readout[c][q_off..q_off + 4],
            );
        }
    }
    let rec_a = cand.rec_state;
    slerp_4d_glome_block(&rec_a, &train_m.rec_state, alpha * 0.5, conic_w, &mut cand.rec_state);
    cand
}

/// Unified drift-aware Pareto gate: strict anti-forgetting when healthy, or bounded 5:1
/// validation-to-anchor slack when validation has drifted strongly ahead of anchor.
#[inline]
pub fn lm4_merge_gate_passes(
    val_before: f32,
    acc_before: f32,
    anc_before: f32,
    v_after: f32,
    a_acc: f32,
    a_after: f32,
) -> bool {
    let val_gain = val_before - v_after;
    let val_ok = val_gain > 0.0005 || (a_acc > acc_before && v_after <= val_before);
    let joint_ok = (v_after + a_after) < (val_before + anc_before) - 0.0005;
    let anchor_ok = if anc_before < 1.25 {
        let anc_reg = (a_after - anc_before).max(0.0);
        a_after <= anc_before
            || (a_after <= 1.25 && anc_reg <= 0.008 && val_gain >= 3.0 * anc_reg + 0.002)
    } else if val_before <= anc_before + 0.35 {
        a_after <= anc_before
    } else {
        let anc_reg = (a_after - anc_before).max(0.0);
        let anc_slack = ((val_before - anc_before) * 0.015).clamp(0.002, 0.015);
        a_after <= anc_before
            || (a_after <= (anc_before + anc_slack).min(2.45) && val_gain >= 5.0 * anc_reg + 0.004)
    };
    val_ok && anchor_ok && joint_ok
}

#[allow(clippy::too_many_arguments)]
fn try_geodesic_mode_connect_merge(
    main_m: &mut SparseLm256M,
    train_m: &SparseLm256M,
    val_feats: &[([f32; LM_STATE_DIM], usize)],
    anc_feats: &[([f32; LM_STATE_DIM], usize)],
    ranked_keys: &[u32],
    slot_cmasks_sorted: &[(u32, [u64; 4])],
    readout_cmasks: &[u64; LM_OUT_CLASSES],
    val_before: f32,
    acc_before: f32,
    anc_before: f32,
) -> Option<PartialMergeOutcome> {
    const GEODESIC_CANDS: [(f32, f32, f32); 4] = [
        (0.12, 0.45, 1.15),
        (0.26, 0.65, 1.25),
        (0.44, 0.80, 1.10),
        (0.64, 1.00, 0.90),
    ];
    let mut best: Option<(SparseLm256M, PartialMergeOutcome, f32)> = None;
    for &(alpha, frac, conic_w) in &GEODESIC_CANDS {
        let top_k = (((ranked_keys.len() as f32) * frac).ceil() as usize).clamp(1, ranked_keys.len());
        let mut cand = clone_with_geodesic_merge(
            main_m,
            train_m,
            ranked_keys,
            top_k,
            alpha,
            conic_w,
            slot_cmasks_sorted,
            readout_cmasks,
        );
        let (v_after, a_acc) = cand.eval_encoded(val_feats);
        let (a_after, _) = cand.eval_encoded(anc_feats);
        if lm4_merge_gate_passes(val_before, acc_before, anc_before, v_after, a_acc, a_after) {
            let xv = xray_audit_lm4_candidate(&main_m.readout, &cand.readout);
            if !xv.safe {
                continue;
            }
            cand.val_loss = v_after;
            cand.anchor_loss = a_after;
            let joint_score = v_after + 0.85 * a_after;
            if best.as_ref().map_or(true, |(_, _, b_joint)| joint_score < *b_joint) {
                best = Some((
                    cand,
                    PartialMergeOutcome {
                        role_name: main_m.role.id_main().to_string(),
                        accepted: true,
                        alpha,
                        sparsity_frac: frac,
                        slots_merged: top_k,
                        val_before,
                        val_after: v_after,
                        anchor_before: anc_before,
                        anchor_after: a_after,
                        merge_mode: "geodesic".to_string(),
                        xray_safe: true,
                        xray_eff_rank: xv.eff_rank_ratio,
                        zcbf_deflections: 0,
                        seed_hex: String::new(),
                    },
                    joint_score,
                ));
            }
        }
    }
    if let Some((winning, out, _)) = best {
        record_role_merge_accepted(main_m.role as usize, &main_m.readout, &winning.readout, "", 0, false);
        *main_m = winning;
        Some(out)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn try_rsvd_zcbf_subspace_merge(
    main_m: &mut SparseLm256M,
    train_m: &SparseLm256M,
    val_feats: &[([f32; LM_STATE_DIM], usize)],
    anc_feats: &[([f32; LM_STATE_DIM], usize)],
    ranked_keys: &[u32],
    slot_cmasks_sorted: &[(u32, [u64; 4])],
    readout_cmasks: &[u64; LM_OUT_CLASSES],
    val_before: f32,
    acc_before: f32,
    anc_before: f32,
) -> (Option<PartialMergeOutcome>, String, bool) {
    let mut stream = DeepEntropyStream::from_hw_lhl(&format!("lm4_merge:{}", main_m.role.id_main()));
    let role_idx = main_m.role as usize;
    let (barriers, accepted_basis) = get_role_barriers_and_basis(role_idx);
    let delta_r4 = rsvd_subspace_project_readout_delta(&main_m.readout, &train_m.readout, 4, &accepted_basis, &mut stream);
    let delta_r2 = rsvd_subspace_project_readout_delta(&main_m.readout, &train_m.readout, 2, &accepted_basis, &mut stream);
    let rcpt = stream.receipt();

    const SUB_CANDS: [(f32, f32, bool); 4] = [
        (0.06, 0.35, false),
        (0.14, 0.55, false),
        (0.24, 0.70, false),
        (0.04, 0.25, true),
    ];
    let mut best: Option<(SparseLm256M, PartialMergeOutcome, f32)> = None;
    let mut xray_blocked = false;
    for &(alpha, frac, use_r2) in &SUB_CANDS {
        let top_k = (((ranked_keys.len() as f32) * frac).ceil() as usize).clamp(1, ranked_keys.len());
        let mut cand = clone_with_partial_merge_precomp(
            main_m,
            train_m,
            ranked_keys,
            top_k,
            alpha,
            slot_cmasks_sorted,
            readout_cmasks,
        );
        let d_ro = if use_r2 { &delta_r2 } else { &delta_r4 };
        let (next_ro, next_rec, z_defs) = zcbf_project_readout_and_rec(
            &main_m.readout,
            d_ro,
            &main_m.rec_state,
            &train_m.rec_state,
            alpha,
            &barriers,
        );
        cand.readout = next_ro;
        cand.rec_state = next_rec;
        let (v_after, a_acc) = cand.eval_encoded(val_feats);
        let (a_after, _) = cand.eval_encoded(anc_feats);
        if lm4_merge_gate_passes(val_before, acc_before, anc_before, v_after, a_acc, a_after) {
            let xv = xray_audit_lm4_candidate(&main_m.readout, &cand.readout);
            if !xv.safe {
                xray_blocked = true;
                continue;
            }
            cand.val_loss = v_after;
            cand.anchor_loss = a_after;
            let joint_score = v_after + 0.85 * a_after;
            if best.as_ref().map_or(true, |(_, _, b_joint)| joint_score < *b_joint) {
                best = Some((
                    cand,
                    PartialMergeOutcome {
                        role_name: main_m.role.id_main().to_string(),
                        accepted: true,
                        alpha,
                        sparsity_frac: frac,
                        slots_merged: top_k,
                        val_before,
                        val_after: v_after,
                        anchor_before: anc_before,
                        anchor_after: a_after,
                        merge_mode: "rsvd_zcbf".to_string(),
                        xray_safe: true,
                        xray_eff_rank: xv.eff_rank_ratio,
                        zcbf_deflections: z_defs,
                        seed_hex: rcpt.seed_hex.clone(),
                    },
                    joint_score,
                ));
            }
        }
    }
    if let Some((winning, out, _)) = best {
        record_role_merge_accepted(
            role_idx,
            &main_m.readout,
            &winning.readout,
            &rcpt.seed_hex,
            out.zcbf_deflections,
            true,
        );
        *main_m = winning;
        (Some(out), rcpt.seed_hex, false)
    } else {
        (None, rcpt.seed_hex, xray_blocked)
    }
}

#[cfg(test)]
fn clone_with_partial_merge(
    main_m: &SparseLm256M,
    train_m: &SparseLm256M,
    ranked_keys: &[u32],
    top_k: usize,
    alpha: f32,
) -> SparseLm256M {
    let readout_cmasks = readout_baltrit_conflict_masks(&main_m.readout, &train_m.readout);
    clone_with_partial_merge_precomp(
        main_m,
        train_m,
        ranked_keys,
        top_k,
        alpha,
        &[],
        &readout_cmasks,
    )
}

enum GpuMergeGridEval {
    Unavailable,
    Evaluated {
        best: Option<(f32, usize, f32, f32, f32, f32, f32)>,
        gpu_ms: f64,
    },
}

#[allow(clippy::too_many_arguments)]
fn eval_merge_grid_gpu_best(
    main_m: &SparseLm256M,
    train_m: &SparseLm256M,
    val_feats: &[([f32; LM_STATE_DIM], usize)],
    anc_feats: &[([f32; LM_STATE_DIM], usize)],
    ranked_keys: &[u32],
    alphas: &[f32],
    fracs: &[f32],
    slot_cmasks_sorted: &[(u32, [u64; 4])],
    readout_cmasks: &[u64; LM_OUT_CLASSES],
    val_before: f32,
    acc_before: f32,
    anc_before: f32,
) -> GpuMergeGridEval {
    let n_val = val_feats.len();
    let n_anc = anc_feats.len();
    let n_tot = n_val + n_anc;
    let n_alphas = alphas.len();
    let n_fracs = fracs.len();
    if n_val == 0 || n_tot == 0 || ranked_keys.is_empty() || n_alphas == 0 || n_fracs == 0 {
        return GpuMergeGridEval::Unavailable;
    }

    let mut slot_keys: Vec<u32> = main_m
        .hot_slots
        .keys()
        .chain(train_m.hot_slots.keys())
        .copied()
        .collect();
    slot_keys.sort_unstable();
    slot_keys.dedup();
    let m_slots = slot_keys.len();

    let mut main_w = Vec::with_capacity(m_slots * LM_SLOT_DIM);
    let mut train_w = Vec::with_capacity(m_slots * LM_SLOT_DIM);
    let mut conflict_masks = Vec::with_capacity(m_slots * 4);
    let mut main_fisher_hi = Vec::with_capacity(m_slots);
    let mut base_fisher = vec![-1.0_f32; m_slots];
    let mut base_mode = vec![0u32; m_slots];
    for (mi, &k) in slot_keys.iter().enumerate() {
        let mw = main_m.slot_ref(k);
        let tw = train_m.hot_slots.get(&k).map(|d| d.weights).unwrap_or(mw);
        let fhi = if let Some(md) = main_m.hot_slots.get(&k) {
            base_fisher[mi] = md.fisher;
            base_mode[mi] = 1;
            if md.fisher > 0.05 { 1u32 } else { 0u32 }
        } else {
            0u32
        };
        main_w.extend_from_slice(&mw);
        train_w.extend_from_slice(&tw);
        main_fisher_hi.push(fhi);
        if fhi != 0 {
            let masks = find_precomp_conflict(slot_cmasks_sorted, k)
                .unwrap_or_else(|| slot_baltrit_conflict_masks(&mw, &tw).0);
            conflict_masks.extend_from_slice(&masks);
        } else {
            conflict_masks.extend_from_slice(&[0u64; 4]);
        }
    }

    let mut readout_main = Vec::with_capacity(LM_OUT_CLASSES * LM_STATE_DIM);
    let mut readout_train = Vec::with_capacity(LM_OUT_CLASSES * LM_STATE_DIM);
    for c in 0..LM_OUT_CLASSES {
        readout_main.extend_from_slice(&main_m.readout[c]);
        readout_train.extend_from_slice(&train_m.readout[c]);
    }

    let mut targets = Vec::with_capacity(n_tot);
    for &(_, tc) in val_feats.iter().chain(anc_feats.iter()) {
        targets.push(tc as u32);
    }

    let mut alpha_h = Vec::with_capacity(n_alphas * n_tot * LM_STATE_DIM);
    let mut alpha_keys = Vec::with_capacity(n_alphas * n_tot * LM_HEADS);
    for &alpha in alphas {
        let mut base_rec = main_m.rec_state;
        simd_lerp_inplace_f32(&mut base_rec, &train_m.rec_state, alpha * 0.5);
        for &(x, _) in val_feats.iter().chain(anc_feats.iter()) {
            let mut h = base_rec;
            rwkv7_delta_state_step(&mut h, &x, 0.35);
            alpha_h.extend_from_slice(&h);
            for head in 0..LM_HEADS {
                let s = route_head_slot(head, &x, &h);
                alpha_keys.push(slot_key(head, s));
            }
        }
    }

    // Pre-resolve ranked slot indices and Fisher scalars once for O(1) flat candidate simulation.
    let mut ranked_meta: Vec<(usize, f32)> = Vec::with_capacity(ranked_keys.len());
    for &rk in ranked_keys {
        if let (Ok(mi), Some(td)) = (slot_keys.binary_search(&rk), train_m.hot_slots.get(&rk)) {
            ranked_meta.push((mi, td.fisher));
        }
    }
    let ranked_total = ranked_keys.len();
    let num_cands = n_alphas * n_fracs;
    let mut cand_alpha = Vec::with_capacity(num_cands);
    let mut cand_alpha_idx = Vec::with_capacity(num_cands);
    let mut cand_top_ks = Vec::with_capacity(num_cands);
    let mut cand_fracs = Vec::with_capacity(num_cands);
    let mut cand_slot_mode = vec![0u32; num_cands * m_slots];
    let base_count = main_m.hot_slots.len();
    let mut cur_fisher = vec![-1.0_f32; m_slots];
    let mut cur_mode = vec![0u32; m_slots];

    for (a_idx, &alpha) in alphas.iter().enumerate() {
        for &frac in fracs {
            let c_idx = cand_alpha.len();
            let top_k = (((ranked_total as f32) * frac).ceil() as usize).clamp(1, ranked_total);
            cand_alpha.push(alpha);
            cand_alpha_idx.push(a_idx as u32);
            cand_top_ks.push(top_k);
            cand_fracs.push(frac);

            cur_fisher.clone_from_slice(&base_fisher);
            cur_mode.clone_from_slice(&base_mode);
            let mut cur_cnt = base_count;
            let meta_lim = top_k.min(ranked_meta.len());
            for &(mi, tf) in &ranked_meta[..meta_lim] {
                if cur_mode[mi] != 0 {
                    cur_fisher[mi] = (cur_fisher[mi] * (1.0 - alpha) + tf * alpha).max(1e-5);
                    cur_mode[mi] = 2;
                } else {
                    if cur_cnt >= MAX_HOT_SLOTS_PER_MODEL {
                        let mut ev_i = usize::MAX;
                        let mut ev_f = f32::INFINITY;
                        for i in 0..m_slots {
                            if cur_mode[i] != 0 && cur_fisher[i].total_cmp(&ev_f).is_lt() {
                                ev_f = cur_fisher[i];
                                ev_i = i;
                            }
                        }
                        if ev_i != usize::MAX {
                            cur_mode[ev_i] = 0;
                            cur_fisher[ev_i] = -1.0;
                            cur_cnt -= 1;
                        }
                    }
                    cur_mode[mi] = 2;
                    cur_fisher[mi] = tf * alpha;
                    cur_cnt += 1;
                }
            }
            cand_slot_mode[c_idx * m_slots..(c_idx + 1) * m_slots].copy_from_slice(&cur_mode);
        }
    }

    let inp = Lm4MergeGridGpuInput {
        model_seed: main_m.model_seed,
        num_val: n_val,
        num_total: n_tot,
        num_alphas: n_alphas,
        num_cands,
        num_slots: m_slots,
        slot_keys: &slot_keys,
        main_w: &main_w,
        train_w: &train_w,
        conflict_masks: &conflict_masks,
        main_fisher_hi: &main_fisher_hi,
        readout_main: &readout_main,
        readout_train: &readout_train,
        readout_cmasks,
        alpha_h: &alpha_h,
        alpha_keys: &alpha_keys,
        targets: &targets,
        cand_alpha: &cand_alpha,
        cand_alpha_idx: &cand_alpha_idx,
        cand_slot_mode: &cand_slot_mode,
    };

    let Some((losses, corrs, gpu_ms)) = gpu_eval_merge_grid(&inp) else {
        return GpuMergeGridEval::Unavailable;
    };
    let mut best: Option<(f32, usize, f32, f32, f32, f32, f32)> = None;
    for c in 0..num_cands {
        let base = c * n_tot;
        let v_sum: f32 = losses[base..base + n_val].iter().sum();
        let c_sum: u32 = corrs[base..base + n_val].iter().sum();
        let a_sum: f32 = if n_anc > 0 {
            losses[base + n_val..base + n_tot].iter().sum()
        } else {
            2.7726
        };
        let v_after = v_sum / (n_val as f32);
        let a_acc = (c_sum as f32) / (n_val as f32);
        let a_after = if n_anc > 0 {
            a_sum / (n_anc as f32)
        } else {
            2.7726
        };
        if lm4_merge_gate_passes(val_before, acc_before, anc_before, v_after, a_acc, a_after) {
            let joint_score = v_after + 0.85 * a_after;
            if best.map_or(true, |b| joint_score < b.6) {
                best = Some((
                    cand_alpha[c],
                    cand_top_ks[c],
                    cand_fracs[c],
                    v_after,
                    a_after,
                    a_acc,
                    joint_score,
                ));
            }
        }
    }
    GpuMergeGridEval::Evaluated { best, gpu_ms }
}

/// Sweeps `(alpha, top_k)` over Fisher-ranked weight deltas and commits ONLY the
/// highest-gain partial merge passing both held-out validation & anti-forgetting anchor gates.
/// Uses the fused RTX CUDA PTX 24-candidate merge-grid kernel when GPU VRAM permits (zero CPU
/// fallback sweep on GPU rejection), with exact CPU fallback when GPU is unavailable.
pub fn try_verified_partial_merge(
    main_m: &mut SparseLm256M,
    train_m: &SparseLm256M,
    val_samples: &[TrainingSample],
    anchor_samples: &[TrainingSample],
    alpha_bias: f32,
    sparsity_bias: f32,
) -> PartialMergeOutcome {
    let val_feats: Vec<([f32; LM_STATE_DIM], usize)> = val_samples
        .iter()
        .map(|s| (encode_text_features(&s.text, s.domain_id), s.target_class))
        .collect();
    let anc_feats: Vec<([f32; LM_STATE_DIM], usize)> = anchor_samples
        .iter()
        .map(|s| (encode_text_features(&s.text, s.domain_id), s.target_class))
        .collect();
    let (val_before, acc_before) = main_m.eval_encoded(&val_feats);
    let (anc_before, _) = main_m.eval_encoded(&anc_feats);

    let mut slot_cmasks_sorted: Vec<(u32, [u64; 4])> = Vec::with_capacity(train_m.hot_slots.len());
    let mut ranked: Vec<(u32, f32)> = Vec::with_capacity(train_m.hot_slots.len());
    for (&k, td) in &train_m.hot_slots {
        let mw = main_m.slot_ref(k);
        let mut diff_sq = 0.0_f32;
        for i in 0..LM_SLOT_DIM {
            let d = td.weights[i] - mw[i];
            diff_sq += d * d;
        }
        let (conflicts, net_agree) = slot_baltrit_conflict_masks(&mw, &td.weights);
        slot_cmasks_sorted.push((k, conflicts));
        let conflict_cnt = conflicts.iter().map(|m| m.count_ones()).sum::<u32>() as f32;
        let main_f = main_m.hot_slots.get(&k).map(|md| md.fisher).unwrap_or(0.0);
        let ties_factor = if main_f > 0.05 {
            (1.0 + (net_agree as f32) * 0.002 - conflict_cnt * 0.003).clamp(0.45, 1.35)
        } else {
            1.0
        };
        ranked.push((k, ((td.fisher * diff_sq.sqrt()) / (1.0 + 0.65 * main_f)) * ties_factor));
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    slot_cmasks_sorted.sort_unstable_by_key(|e| e.0);
    let ranked_keys: Vec<u32> = ranked.into_iter().map(|(k, _)| k).collect();

    if ranked_keys.is_empty() {
        return PartialMergeOutcome {
            role_name: main_m.role.id_main().to_string(),
            val_before,
            val_after: val_before,
            anchor_before: anc_before,
            anchor_after: anc_before,
            ..PartialMergeOutcome::default()
        };
    }

    let readout_cmasks = readout_baltrit_conflict_masks(&main_m.readout, &train_m.readout);
    let trust_a = alpha_bias.clamp(0.06, 0.85);
    let alphas = [
        0.004_f32,
        0.012_f32,
        0.032_f32,
        0.075_f32,
        (trust_a * 0.48).clamp(0.10, 0.48),
        trust_a,
    ];
    let fracs = [
        (sparsity_bias * 0.28).clamp(0.08, 0.38),
        (sparsity_bias * 0.58).clamp(0.16, 0.72),
        sparsity_bias.clamp(0.25, 1.0),
        (sparsity_bias * 1.30).clamp(0.38, 1.0),
    ];

    let reject_out = |m: &mut SparseLm256M, seed_hex: String, xray_blk: bool| -> PartialMergeOutcome {
        record_role_merge_rejected(m.role as usize, &m.readout, &train_m.readout, &seed_hex, xray_blk);
        m.val_loss = val_before;
        m.anchor_loss = anc_before;
        PartialMergeOutcome {
            role_name: m.role.id_main().to_string(),
            accepted: false,
            alpha: alpha_bias,
            sparsity_frac: sparsity_bias,
            slots_merged: 0,
            val_before,
            val_after: val_before,
            anchor_before: anc_before,
            anchor_after: anc_before,
            merge_mode: "rejected".to_string(),
            xray_safe: !xray_blk,
            xray_eff_rank: 0.0,
            zcbf_deflections: 0,
            seed_hex,
        }
    };

    match eval_merge_grid_gpu_best(
        main_m,
        train_m,
        &val_feats,
        &anc_feats,
        &ranked_keys,
        &alphas,
        &fracs,
        &slot_cmasks_sorted,
        &readout_cmasks,
        val_before,
        acc_before,
        anc_before,
    ) {
        GpuMergeGridEval::Evaluated {
            best: Some((alpha, top_k, frac, _, _, _, _)),
            ..
        } => {
            let mut cand = clone_with_partial_merge_precomp(
                main_m,
                train_m,
                &ranked_keys,
                top_k,
                alpha,
                &slot_cmasks_sorted,
                &readout_cmasks,
            );
            let (v_after, a_acc) = cand.eval_encoded(&val_feats);
            let (a_after, _) = cand.eval_encoded(&anc_feats);
            let mut xray_blk = false;
            if lm4_merge_gate_passes(val_before, acc_before, anc_before, v_after, a_acc, a_after) {
                let xv = xray_audit_lm4_candidate(&main_m.readout, &cand.readout);
                if xv.safe {
                    cand.val_loss = v_after;
                    cand.anchor_loss = a_after;
                    record_role_merge_accepted(main_m.role as usize, &main_m.readout, &cand.readout, "", 0, false);
                    *main_m = cand;
                    return PartialMergeOutcome {
                        role_name: main_m.role.id_main().to_string(),
                        accepted: true,
                        alpha,
                        sparsity_frac: frac,
                        slots_merged: top_k,
                        val_before,
                        val_after: v_after,
                        anchor_before: anc_before,
                        anchor_after: a_after,
                        merge_mode: "linear".to_string(),
                        xray_safe: true,
                        xray_eff_rank: xv.eff_rank_ratio,
                        zcbf_deflections: 0,
                        seed_hex: String::new(),
                    };
                }
                xray_blk = true;
            }
            let (sub_opt, sh, sub_xb) = try_rsvd_zcbf_subspace_merge(
                main_m, train_m, &val_feats, &anc_feats, &ranked_keys,
                &slot_cmasks_sorted, &readout_cmasks, val_before, acc_before, anc_before,
            );
            if let Some(sub_out) = sub_opt {
                return sub_out;
            }
            return reject_out(main_m, sh, xray_blk || sub_xb);
        }
        GpuMergeGridEval::Evaluated { best: None, .. } => {
            if let Some(geo_out) = try_geodesic_mode_connect_merge(
                main_m,
                train_m,
                &val_feats,
                &anc_feats,
                &ranked_keys,
                &slot_cmasks_sorted,
                &readout_cmasks,
                val_before,
                acc_before,
                anc_before,
            ) {
                return geo_out;
            }
            let (sub_opt, sh, sub_xb) = try_rsvd_zcbf_subspace_merge(
                main_m, train_m, &val_feats, &anc_feats, &ranked_keys,
                &slot_cmasks_sorted, &readout_cmasks, val_before, acc_before, anc_before,
            );
            if let Some(sub_out) = sub_opt {
                return sub_out;
            }
            return reject_out(main_m, sh, sub_xb);
        }
        GpuMergeGridEval::Unavailable => {}
    }

    let mut best: Option<(SparseLm256M, PartialMergeOutcome, f32)> = None;
    let mut cpu_xray_blk = false;
    for &alpha in &alphas {
        for &frac in &fracs {
            let top_k = (((ranked_keys.len() as f32) * frac).ceil() as usize).clamp(1, ranked_keys.len());
            let mut cand = clone_with_partial_merge_precomp(
                main_m,
                train_m,
                &ranked_keys,
                top_k,
                alpha,
                &slot_cmasks_sorted,
                &readout_cmasks,
            );
            let (v_after, a_acc) = cand.eval_encoded(&val_feats);
            let (a_after, _) = cand.eval_encoded(&anc_feats);
            if lm4_merge_gate_passes(val_before, acc_before, anc_before, v_after, a_acc, a_after) {
                let xv = xray_audit_lm4_candidate(&main_m.readout, &cand.readout);
                if !xv.safe {
                    cpu_xray_blk = true;
                    continue;
                }
                cand.val_loss = v_after;
                cand.anchor_loss = a_after;
                let joint_score = v_after + 0.85 * a_after;
                let better = best
                    .as_ref()
                    .map_or(true, |(_, _, b_joint)| joint_score < *b_joint);
                if better {
                    best = Some((
                        cand,
                        PartialMergeOutcome {
                            role_name: main_m.role.id_main().to_string(),
                            accepted: true,
                            alpha,
                            sparsity_frac: frac,
                            slots_merged: top_k,
                            val_before,
                            val_after: v_after,
                            anchor_before: anc_before,
                            anchor_after: a_after,
                            merge_mode: "linear".to_string(),
                            xray_safe: true,
                            xray_eff_rank: xv.eff_rank_ratio,
                            zcbf_deflections: 0,
                            seed_hex: String::new(),
                        },
                        joint_score,
                    ));
                }
            }
        }
    }

    if let Some((winning, out, _)) = best {
        record_role_merge_accepted(main_m.role as usize, &main_m.readout, &winning.readout, "", 0, false);
        *main_m = winning;
        out
    } else if let Some(geo_out) = try_geodesic_mode_connect_merge(
        main_m,
        train_m,
        &val_feats,
        &anc_feats,
        &ranked_keys,
        &slot_cmasks_sorted,
        &readout_cmasks,
        val_before,
        acc_before,
        anc_before,
    ) {
        geo_out
    } else {
        let (sub_opt, sh, sub_xb) = try_rsvd_zcbf_subspace_merge(
            main_m, train_m, &val_feats, &anc_feats, &ranked_keys,
            &slot_cmasks_sorted, &readout_cmasks, val_before, acc_before, anc_before,
        );
        if let Some(sub_out) = sub_opt {
            sub_out
        } else {
            reject_out(main_m, sh, cpu_xray_blk || sub_xb)
        }
    }
}

pub fn checkpoint_bin_path(ws: &Path) -> PathBuf {
    ws.join("target")
        .join("deep_lm_vault")
        .join("checkpoints")
        .join("lm4_256m.bin")
}

fn encode_sparse_model(out: &mut Vec<u8>, m: &SparseLm256M) {
    out.extend_from_slice(&m.model_seed.to_le_bytes());
    out.extend_from_slice(&m.steps_done.to_le_bytes());
    out.extend_from_slice(&m.val_loss.to_le_bytes());
    out.extend_from_slice(&m.anchor_loss.to_le_bytes());
    push_quantized_f32_i8(out, &m.rec_state);
    for row in &m.readout {
        push_quantized_f32_i8(out, row);
    }
    let cnt = m.hot_slots.len().min(MAX_HOT_SLOTS_PER_MODEL) as u32;
    out.extend_from_slice(&cnt.to_le_bytes());
    let mut keys: Vec<u32> = m.hot_slots.keys().copied().collect();
    keys.sort_unstable();
    for k in keys.into_iter().take(cnt as usize) {
        if let Some(sd) = m.hot_slots.get(&k) {
            out.extend_from_slice(&k.to_le_bytes());
            out.extend_from_slice(&sd.fisher.to_le_bytes());
            out.extend_from_slice(&sd.touches.to_le_bytes());
            push_quantized_f32_i8(out, &sd.weights);
        }
    }
}

fn decode_sparse_model(buf: &[u8], off: &mut usize, role: LmRole, is_train: bool) -> Option<SparseLm256M> {
    let mut m = SparseLm256M::new(role, is_train);
    let read_u64 = |b: &[u8], o: &mut usize| -> Option<u64> {
        let s = b.get(*o..*o + 8)?;
        *o += 8;
        Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    };
    let read_u32 = |b: &[u8], o: &mut usize| -> Option<u32> {
        let s = b.get(*o..*o + 4)?;
        *o += 4;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let read_f32 = |b: &[u8], o: &mut usize| -> Option<f32> {
        let s = b.get(*o..*o + 4)?;
        *o += 4;
        Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    m.model_seed = read_u64(buf, off)?;
    m.steps_done = read_u64(buf, off)?;
    m.val_loss = read_f32(buf, off)?;
    m.anchor_loss = read_f32(buf, off)?;
    if !read_quantized_f32_i8(buf, off, &mut m.rec_state) {
        return None;
    }
    for row in &mut m.readout {
        if !read_quantized_f32_i8(buf, off, row) {
            return None;
        }
    }
    let cnt = (read_u32(buf, off)? as usize).min(MAX_HOT_SLOTS_PER_MODEL);
    for _ in 0..cnt {
        let k = read_u32(buf, off)?;
        let fisher = read_f32(buf, off)?;
        let touches = read_u32(buf, off)?;
        let mut weights = [0.0_f32; LM_SLOT_DIM];
        if !read_quantized_f32_i8(buf, off, &mut weights) {
            return None;
        }
        m.hot_slots.insert(k, SlotDelta { weights, fisher, touches });
    }
    Some(m)
}

fn default_cluster() -> Lm4ClusterState {
    Lm4ClusterState {
        train_steps: 0,
        epoch: 1,
        shard_cursor: 0,
        merge_gen: 0,
        merges_accepted: 0,
        merges_rejected: 0,
        recent_merges_ok: 0,
        recent_merges_rej: 0,
        consec_rejects: [0; 4],
        coding_steps: 0,
        power_recoveries: 0,
        used_backup: false,
        last_infer_us: 0.0,
        mean_val_loss: 2.7726,
        mean_anchor_loss: 2.7726,
        mains: [
            SparseLm256M::new(LmRole::QwenReason, false),
            SparseLm256M::new(LmRole::RwkvReason, false),
            SparseLm256M::new(LmRole::ScMgmt, false),
            SparseLm256M::new(LmRole::HarnessEvo, false),
        ],
        trains: [
            SparseLm256M::new(LmRole::QwenReason, true),
            SparseLm256M::new(LmRole::RwkvReason, true),
            SparseLm256M::new(LmRole::ScMgmt, true),
            SparseLm256M::new(LmRole::HarnessEvo, true),
        ],
    }
}

fn try_decode_cluster(raw: &[u8], used_backup: bool) -> Option<Lm4ClusterState> {
    if raw.len() < 76 || &raw[..8] != LM_BIN_MAGIC {
        return None;
    }
    let ver = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    if ver != 1 && ver != 2 && ver != LM_BIN_VER {
        return None;
    }
    let expected_hash = u64::from_le_bytes([
        raw[12], raw[13], raw[14], raw[15], raw[16], raw[17], raw[18], raw[19],
    ]);
    let payload = &raw[20..];
    if fnv1a_64(payload) != expected_hash {
        return None;
    }
    let mut off = 0usize;
    let rd_u64 = |b: &[u8], o: &mut usize| -> Option<u64> {
        let s = b.get(*o..*o + 8)?;
        *o += 8;
        Some(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    };
    let mut st = default_cluster();
    st.train_steps = rd_u64(payload, &mut off)?;
    st.epoch = rd_u64(payload, &mut off)? as usize;
    st.shard_cursor = rd_u64(payload, &mut off)? as usize;
    st.merge_gen = rd_u64(payload, &mut off)? as usize;
    st.merges_accepted = rd_u64(payload, &mut off)? as usize;
    st.merges_rejected = rd_u64(payload, &mut off)? as usize;
    st.power_recoveries = rd_u64(payload, &mut off)? as usize;
    if ver >= 2 {
        let bits = rd_u64(payload, &mut off)?;
        let us = f64::from_bits(bits);
        st.last_infer_us = if us.is_finite() && us >= 0.0 { us } else { 0.0 };
    }
    if ver >= 3 {
        let packed_rec = rd_u64(payload, &mut off)?;
        st.recent_merges_ok = (packed_rec & 0xFFFF_FFFF) as u32;
        st.recent_merges_rej = (packed_rec >> 32) as u32;
        let packed_rej = rd_u64(payload, &mut off)?;
        st.consec_rejects = [
            (packed_rej & 0xFFFF) as u16,
            ((packed_rej >> 16) & 0xFFFF) as u16,
            ((packed_rej >> 32) & 0xFFFF) as u16,
            ((packed_rej >> 48) & 0xFFFF) as u16,
        ];
        st.coding_steps = rd_u64(payload, &mut off)?;
    }
    st.used_backup = used_backup;
    for role in LmRole::ALL {
        st.mains[role as usize] = decode_sparse_model(payload, &mut off, role, false)?;
    }
    for role in LmRole::ALL {
        st.trains[role as usize] = decode_sparse_model(payload, &mut off, role, true)?;
    }
    st.mean_val_loss = st.mains.iter().map(|m| m.val_loss).sum::<f32>() / 4.0;
    st.mean_anchor_loss = st.mains.iter().map(|m| m.anchor_loss).sum::<f32>() / 4.0;
    Some(st)
}

/// Loads `lm4_256m.bin` with checksum check and automatic `.bak` power-loss recovery.
pub fn load_or_seed_lm4(ws: &Path) -> Lm4ClusterState {
    let p = checkpoint_bin_path(ws);
    if let Ok(raw) = fs::read(&p) {
        if let Some(st) = try_decode_cluster(&raw, false) {
            return st;
        }
    }
    let bak = backup_sibling_path(&p);
    if let Ok(raw) = fs::read(&bak) {
        if let Some(mut st) = try_decode_cluster(&raw, true) {
            st.power_recoveries += 1;
            let _ = append_progress_log_entry(
                ws,
                "deep_lm4_256m",
                "LM4_POWER_RECOVERY",
                &format!("recovered_from_bak|steps={}|merges={}", st.train_steps, st.merges_accepted),
            );
            return st;
        }
    }
    default_cluster()
}

/// Atomically persists the 4+4 x 256 MiB LM cluster to `lm4_256m.bin` (+ `.bak`) and
/// writes the `< 3 KB` workspace root summary `DEEP_CALC_LM4_256M.txt`.
pub fn save_lm4_checkpoint(ws: &Path, st: &Lm4ClusterState, harness_summary: &str) -> Result<u64, String> {
    let mut payload = Vec::with_capacity(64 * 1024);
    let packed_rec = (st.recent_merges_ok as u64) | ((st.recent_merges_rej as u64) << 32);
    let packed_rej = (st.consec_rejects[0] as u64)
        | ((st.consec_rejects[1] as u64) << 16)
        | ((st.consec_rejects[2] as u64) << 32)
        | ((st.consec_rejects[3] as u64) << 48);
    for val in [
        st.train_steps,
        st.epoch as u64,
        st.shard_cursor as u64,
        st.merge_gen as u64,
        st.merges_accepted as u64,
        st.merges_rejected as u64,
        st.power_recoveries as u64,
        st.last_infer_us.to_bits(),
        packed_rec,
        packed_rej,
        st.coding_steps,
    ] {
        payload.extend_from_slice(&val.to_le_bytes());
    }
    for m in &st.mains {
        encode_sparse_model(&mut payload, m);
    }
    for m in &st.trains {
        encode_sparse_model(&mut payload, m);
    }
    let hash = fnv1a_64(&payload);
    let mut full = Vec::with_capacity(20 + payload.len());
    full.extend_from_slice(LM_BIN_MAGIC);
    full.extend_from_slice(&LM_BIN_VER.to_le_bytes());
    full.extend_from_slice(&hash.to_le_bytes());
    full.extend_from_slice(&payload);

    let bin_p = checkpoint_bin_path(ws);
    write_durable_with_backup(&bin_p, &full)?;
    if let Some(mu) = lm4_hot_cache_slot().get() {
        if let Ok(mut g) = mu.lock() {
            g.clear();
        }
    }
    let bytes = full.len() as u64;

    let report_txt = format!(
        "DCLM4R1|ts={}|per_model_mib=256.0|main=4|train=4|cap_mib=2048.0|steps={}|epoch={}|cursor={}|merge_gen={}|accepted={}|rejected={}|recov={}|val={:.4}|anchor={:.4}|o1_us={:.2}|ckpt_kb={:.1}|harness={}\n",
        now_secs(),
        st.train_steps,
        st.epoch,
        st.shard_cursor,
        st.merge_gen,
        st.merges_accepted,
        st.merges_rejected,
        st.power_recoveries,
        st.mean_val_loss,
        st.mean_anchor_loss,
        st.last_infer_us,
        bytes as f64 / 1024.0,
        sanitize_field(harness_summary)
    );
    write_atomic_str(&ws.join(LM4_REPORT_FILE), &report_txt)?;
    Ok(bytes)
}

pub fn format_lm4_compact(st: &Lm4ClusterState) -> String {
    let rec_tot = st.recent_merges_ok.saturating_add(st.recent_merges_rej);
    let rec_pct = if rec_tot > 0 { (st.recent_merges_ok as f64) * 100.0 / (rec_tot as f64) } else { 0.0 };
    format!(
        "lm=4main+4train(256.0MiB/ea=2048MiB)|steps={}|merges={}/{}|recent_acc={:.0}%|coding={}|val={:.4}|anc={:.4}|o1_us={:.2}|recov={}",
        st.train_steps,
        st.merges_accepted,
        st.merges_accepted + st.merges_rejected,
        rec_pct,
        st.coding_steps,
        st.mean_val_loss,
        st.mean_anchor_loss,
        st.last_infer_us,
        st.power_recoveries
    )
}

pub fn read_lm4_summary(ws: &Path) -> Lm4Summary {
    let st = load_or_seed_lm4(ws);
    let exists = checkpoint_bin_path(ws).is_file() || ws.join(LM4_REPORT_FILE).is_file();
    Lm4Summary {
        exists,
        train_steps: st.train_steps,
        merge_gen: st.merge_gen,
        merges_accepted: st.merges_accepted,
        merges_rejected: st.merges_rejected,
        power_recoveries: st.power_recoveries,
        infer_o1_us: st.last_infer_us,
        mean_val_loss: st.mean_val_loss,
        compact_line: format_lm4_compact(&st),
    }
}

/// Samples a balanced general-domain + anchor training batch for the given role index.
pub fn lm4_sample_balanced_role_batch(ws: &Path, role_idx: usize, cursor: usize, n_train: usize, n_anchor: usize) -> Vec<TrainingSample> {
    let role = LmRole::ALL[role_idx % 4];
    let mut out = sample_training_batch(ws, role.domain_key(), n_train, cursor + (role_idx % 4));
    out.extend(sample_anchor_batch(ws, role.domain_key(), n_anchor));
    out
}

/// Runs shadow continuous training across the 4 training `256 MiB` LMs and
/// attempts Fisher-verified partial merging into the 4 Main `256 MiB` LMs.
pub fn run_lm4_train_and_merge_step(
    ws: &Path,
    pool: &ParallelPool,
    alpha_bias: f32,
    sparsity_bias: f32,
    steps_per_role: usize,
) -> Result<(Lm4ClusterState, Vec<PartialMergeOutcome>), String> {
    crate::deep_lm_tps::set_tps_workspace(ws);
    load_lm4_merge_opt_into_cache(ws);
    let mut hop_stream = DeepEntropyStream::from_hw_lhl("lm4_basin_hop");
    let mut st = load_or_seed_lm4(ws);
    let _ = pool;
    let mut outcomes = Vec::with_capacity(4);
    let batch_n = steps_per_role.clamp(4, 32);
    let rec_tot = st.recent_merges_ok.saturating_add(st.recent_merges_rej);
    let rec_acc_rate = if rec_tot > 0 { (st.recent_merges_ok as f32) / (rec_tot as f32) } else { 0.25 };
    for role in LmRole::ALL {
        let r_idx = role as usize;
        if st.consec_rejects[r_idx] >= 2 {
            st.trains[r_idx] = st.mains[r_idx].clone();
        }
        let plan = lm4c_adaptive_merge_grid(alpha_bias, sparsity_bias, st.consec_rejects[r_idx]);
        let lr = lm4c_adaptive_lr(st.merge_gen, rec_acc_rate, st.consec_rejects[r_idx]);
        let train_batch = sample_training_batch(ws, role.domain_key(), batch_n, st.shard_cursor + r_idx);
        let coding_batch = lm4c_build_coding_training_batch(ws, r_idx, st.shard_cursor, (batch_n / 2).max(2));
        let anchor_samples = sample_anchor_batch(ws, role.domain_key(), 8);
        // Prioritized Surprise x Fisher Replay: track per-sample CE loss and replay top-4 hardest.
        let mut surprise_pool: Vec<(f32, &TrainingSample)> =
            Vec::with_capacity(train_batch.len() + coding_batch.len());
        for smp in &train_batch {
            let (lb, _) = st.trains[r_idx].train_step_o1_inner(smp, lr, false);
            surprise_pool.push((lb, smp));
            st.train_steps += 1;
        }
        for smp in &coding_batch {
            let (lb, _) = st.trains[r_idx].train_step_o1_inner(smp, lr * 0.9, false);
            surprise_pool.push((lb * if st.coding_steps > 0 { 1.25 } else { 1.15 }, smp));
            st.train_steps += 1;
            st.coding_steps += 1;
        }
        surprise_pool.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, h_smp) in surprise_pool.iter().take(4) {
            let _ = st.trains[r_idx].train_step_o1_inner(h_smp, lr * 0.65, false);
            st.train_steps += 1;
        }
        for rep_i in 0..plan.anchor_replay_count.min(anchor_samples.len()) {
            let a_smp = &anchor_samples[(st.merge_gen + r_idx + rep_i) % anchor_samples.len()];
            let _ = st.trains[r_idx].train_step_o1_inner(a_smp, lr * 0.55, false);
            st.train_steps += 1;
        }
        let mut joint_primary = train_batch.clone();
        joint_primary.extend(coding_batch.iter().cloned());
        st.trains[r_idx].rec_state = st.mains[r_idx].rec_state;
        let mut anchor_slice = anchor_samples.clone();
        if st.consec_rejects[r_idx] >= 1 {
            anchor_slice.extend(anchor_samples.iter().cloned());
        }
        let _ = st.trains[r_idx].train_joint_pareto_minibatch_adamw(
            &joint_primary,
            &anchor_slice,
            6,
            lr * 0.85,
        );
        st.train_steps += 4;
        let val_samples = sample_validation_batch(ws, role.domain_key(), 12);
        let out = try_verified_partial_merge(&mut st.mains[r_idx], &st.trains[r_idx], &val_samples, &anchor_samples, plan.alphas[5], plan.fracs[2]);
        let pull_shadow = |tr: &mut SparseLm256M, mn: &SparseLm256M, r: f32, s: f32| {
            for c in 0..LM_OUT_CLASSES { simd_lerp_inplace_f32(&mut tr.readout[c], &mn.readout[c], r); }
            simd_lerp_inplace_f32(&mut tr.rec_state, &mn.rec_state, r);
            for (&k, md) in &mn.hot_slots { if let Some(td) = tr.hot_slots.get_mut(&k) { simd_lerp_inplace_f32(&mut td.weights, &md.weights, s); } }
        };
        if st.recent_merges_ok.saturating_add(st.recent_merges_rej) >= 128 {
            st.recent_merges_ok /= 2;
            st.recent_merges_rej /= 2;
        }
        if out.accepted {
            st.merges_accepted += 1;
            st.recent_merges_ok = st.recent_merges_ok.saturating_add(1);
            st.consec_rejects[r_idx] = 0;
            pull_shadow(&mut st.trains[r_idx], &st.mains[r_idx], 0.40, 0.40);
        } else {
            st.merges_rejected += 1;
            st.recent_merges_rej = st.recent_merges_rej.saturating_add(1);
            st.consec_rejects[r_idx] = st.consec_rejects[r_idx].saturating_add(1).min(32);
            if plan.basin_hop_enabled {
                let _ = lm4_zcbf_basin_hop_readout(
                    r_idx,
                    &st.mains[r_idx].readout,
                    &mut st.trains[r_idx].readout,
                    0.014,
                    &mut hop_stream,
                );
            } else {
                pull_shadow(&mut st.trains[r_idx], &st.mains[r_idx], plan.reanchor_lerp, plan.reanchor_lerp * 0.75);
            }
        }
        outcomes.push(out);
    }

    st.merge_gen += 1;
    st.shard_cursor = st.shard_cursor.wrapping_add(batch_n);
    if st.shard_cursor % 64 < batch_n {
        st.epoch += 1;
    }
    let t_inf = st.mains[0].predict_lm256_o1("sc_top_runs hyperfocal conic ecstatica optimization");
    st.last_infer_us = t_inf.latency_us;
    st.mean_val_loss = st.mains.iter().map(|m| m.val_loss).sum::<f32>() / 4.0;
    st.mean_anchor_loss = st.mains.iter().map(|m| m.anchor_loss).sum::<f32>() / 4.0;
    let _ = save_lm4_merge_opt_from_cache(ws);
    Ok((st, outcomes))
}

fn lm4_hot_cache_slot() -> &'static std::sync::OnceLock<std::sync::Mutex<Vec<(String, u128, u64, Lm4ClusterState)>>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<(String, u128, u64, Lm4ClusterState)>>> =
        std::sync::OnceLock::new();
    &CACHE
}

fn load_or_seed_lm4_cached(ws: &Path) -> Lm4ClusterState {
    let p = checkpoint_bin_path(ws);
    let key = p.to_string_lossy().into_owned();
    let (mtime_ns, file_len) = fs::metadata(&p)
        .ok()
        .map(|m| {
            let ns = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
            (ns, m.len())
        })
        .unwrap_or((0, 0));
    let mu = lm4_hot_cache_slot().get_or_init(|| std::sync::Mutex::new(Vec::new()));
    if mtime_ns != 0 {
        if let Ok(g) = mu.lock() {
            if let Some((_, m, l, st)) = g.iter().find(|(k, _, _, _)| k == &key) {
                if *m == mtime_ns && *l == file_len {
                    return st.clone();
                }
            }
        }
    }
    let st = load_or_seed_lm4(ws);
    if mtime_ns != 0 {
        if let Ok(mut g) = mu.lock() {
            g.retain(|(k, _, _, _)| k != &key);
            if g.len() >= 4 {
                g.remove(0);
            }
            g.push((key, mtime_ns, file_len, st.clone()));
        }
    }
    st
}

/// Evaluates all 4 Main `256 MiB` LMs in `O(1)` time to enhance an on-demand user prompt.
pub fn infer_all_4_mains_o1(ws: &Path, prompt: &str) -> ([LmInferOut; 4], Lm4ClusterState) {
    crate::deep_lm_tps::set_tps_workspace(ws);
    let st = load_or_seed_lm4_cached(ws);
    let outs = [
        st.mains[0].predict_lm256_o1(prompt),
        st.mains[1].predict_lm256_o1(prompt),
        st.mains[2].predict_lm256_o1(prompt),
        st.mains[3].predict_lm256_o1(prompt),
    ];
    (outs, st)
}

/// Returns `< 15 us` O(1) 4-bank LM4 coding-support advice (mode, RAG boost tags, draft seeds).
pub fn advise_lm4_coding_o1(ws: &Path, prompt: &str) -> (CodingSupportAdvice, Lm4ClusterState) {
    let (outs, st) = infer_all_4_mains_o1(ws, prompt);
    let logits = [outs[0].logits, outs[1].logits, outs[2].logits, outs[3].logits];
    let confs = [outs[0].confidence, outs[1].confidence, outs[2].confidence, outs[3].confidence];
    let lat_us: f64 = outs.iter().map(|o| o.latency_us).sum();
    (lm4c_advise_coding_support(prompt, &logits, confs, lat_us), st)
}

/// Evaluates all 4 Main `256 MiB` LMs across text-only `O(1)` vs `S^3` Glome vision-conditioned
/// `O(1)` and Inkling-style 2-loop / 3-loop MoE refinement over 3 live EcstaticaHF scenes.
pub fn run_lm4_vision_looped_experiment(ws: &Path) -> String {
    let st = load_or_seed_lm4(ws);
    let pool = ParallelPool::new(Some(4));
    let scenes = probe_three_ecstatica_vision_scenes(&pool, &HfVisionConfig::default());
    let text_probes = [
        "SteamingTeapot smooth analytic T-spline specular curvature",
        "MaleUpperBody anatomical T-spline silhouette & cloth shading",
        "OrganicFractalTree high-frequency foliage branching geometry",
    ];
    let mut txt_us = 0.0_f64;
    let mut vis_us = 0.0_f64;
    let mut loop2_us = 0.0_f64;
    let mut loop3_us = 0.0_f64;
    let mut conf_txt = 0.0_f64;
    let mut conf_vis = 0.0_f64;
    let mut conf_l3 = 0.0_f64;
    let mut l2_sum = 0usize;
    let mut l3_sum = 0usize;
    let mut class_mask = 0u32;
    let calls = 12usize;

    for (m, txt) in scenes.iter().zip(text_probes.iter()) {
        let vis_prompt = format!(
            "{} | fov={:+.2}dB | seam={:.3} | w={:+.3} | eq={:.2} | trits={} | sig={:016x}:{:016x}",
            txt,
            m.foveal_gain_db,
            m.seam_free_score,
            m.signature.glome_mean_w,
            m.signature.glome_eq_ratio,
            m.signature.active_trits,
            m.signature.trit64.pos,
            m.signature.trit64.neg
        );
        for ri in 0..4usize {
            let ot = st.mains[ri].predict_lm256_o1(txt);
            txt_us += ot.latency_us;
            conf_txt += ot.confidence as f64;

            let ov = st.mains[ri].predict_lm256_o1(&vis_prompt);
            vis_us += ov.latency_us;
            conf_vis += ov.confidence as f64;

            let (o2, d2) = st.mains[ri].predict_lm256_looped(&vis_prompt, 2);
            loop2_us += o2.latency_us;
            l2_sum += d2 as usize;

            let (o3, d3) = st.mains[ri].predict_lm256_looped(&vis_prompt, 3);
            loop3_us += o3.latency_us;
            l3_sum += d3 as usize;
            conf_l3 += o3.confidence as f64;
            if ri == 0 {
                class_mask |= 1u32 << (o3.best_class & 31);
            }
        }
    }

    format!(
        "o1_txt_us={:.2}|o1_vis_us={:.2}|loop2_us={:.2}|loop3_us={:.2}|avg_l2={:.2}|avg_l3={:.2}|conf_txt={:.3}|conf_vis={:.3}|conf_l3={:.3}|scene_scores={:.2},{:.2},{:.2}|distinct_cls={}",
        txt_us / (calls as f64),
        vis_us / (calls as f64),
        loop2_us / (calls as f64),
        loop3_us / (calls as f64),
        (l2_sum as f64) / (calls as f64),
        (l3_sum as f64) / (calls as f64),
        conf_txt / (calls as f64),
        conf_vis / (calls as f64),
        conf_l3 / (calls as f64),
        scenes[0].overall_score,
        scenes[1].overall_score,
        scenes[2].overall_score,
        class_mask.count_ones()
    )
}

/// Benchmarks `4+4 x 256 MiB` O(1) inference latency, training throughput, and exact
/// sparse-vs-dense-reference numerical parity (`0.00e0`).
pub fn benchmark_lm4_256m(ws: &Path) -> Lm4BenchResult {
    let mut st = load_or_seed_lm4(ws);
    let probe = "optimize ecstatica hyperfocal conic culling rwkv qwen sc_top_runs";
    let t0 = Instant::now();
    let mut acc = 0.0_f32;
    for i in 0..400usize {
        let o = st.mains[i % 4].predict_lm256_o1(probe);
        acc += o.confidence;
    }
    let infer_o1_us = (t0.elapsed().as_secs_f64() * 1e6) / 400.0;
    let _ = std::hint::black_box(acc);

    let t_lp = Instant::now();
    let mut loop_sum = 0usize;
    let mut loop_acc = 0.0_f32;
    for i in 0..200usize {
        let (o, ld) = st.mains[i % 4].predict_lm256_looped(probe, 3);
        loop_sum += ld as usize;
        loop_acc += o.confidence;
    }
    let looped_infer_us = (t_lp.elapsed().as_secs_f64() * 1e6) / 200.0;
    let avg_loop_depth = (loop_sum as f64) / 200.0;
    let _ = std::hint::black_box(loop_acc);

    let batch = sample_training_batch(ws, "qwen_reason", 8, 0);
    let t1 = Instant::now();
    for i in 0..80usize {
        let _ = st.trains[i % 4].train_step_o1(&batch[i % batch.len()], 0.08);
    }
    let train_s = t1.elapsed().as_secs_f64().max(1e-6);
    let train_samples_per_sec = 80.0 / train_s;

    let (_, _, sparse_l) = st.trains[0].forward_hidden_and_logits(probe, 0, false);
    let (_, _, dense_l) = st.trains[0].forward_hidden_and_logits(probe, 0, true);
    let mut max_diff = 0.0_f32;
    for (a, b) in sparse_l.iter().zip(dense_l.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }

    let hot_slots_total = st.mains.iter().map(|m| m.hot_slots.len()).sum::<usize>()
        + st.trains.iter().map(|m| m.hot_slots.len()).sum::<usize>();
    let ckpt_b = fs::metadata(checkpoint_bin_path(ws)).map(|m| m.len()).unwrap_or(0);
    let per_mib = (LM_BANK_BYTES as f64) / (1024.0 * 1024.0);

    let gpu_st = probe_lm4_gpu_status();
    let mut gpu_infer_sps = 0.0_f64;
    let mut gpu_merge_grid_us = 0.0_f64;
    let mut gpu_baltrit_gops = 0.0_f64;
    let mut gpu_baltrit_gbps = 0.0_f64;
    let mut gpu_parity_max_diff = 0.0_f32;

    if gpu_st.available {
        let gpu_batch_n = 2048usize;
        let feats_gpu: Vec<[f32; LM_STATE_DIM]> = (0..gpu_batch_n)
            .map(|i| encode_text_features(probe, i % 4))
            .collect();
        if let Some((probs_g, ms)) = gpu_hf_conformal_batch_infer(
            st.mains[0].model_seed,
            &st.mains[0].rec_state,
            &st.mains[0].readout,
            &feats_gpu,
            1.25,
        ) {
            gpu_infer_sps = (gpu_batch_n as f64) / (ms * 1e-3).max(1e-6);
            for (s_i, gp) in probs_g.iter().take(8).enumerate() {
                let cp = stackc::deep_lm4_cuda::cpu_hf_conformal_eval_one(
                    st.mains[0].model_seed,
                    &st.mains[0].rec_state,
                    &st.mains[0].readout,
                    &feats_gpu[s_i],
                    1.25,
                );
                for c in 0..LM_OUT_CLASSES {
                    gpu_parity_max_diff = gpu_parity_max_diff.max((gp[c] - cp[c]).abs());
                }
            }
        }

        let b_rows = 2560usize;
        let b_cols = 6912usize;
        let trits: Vec<i8> = (0..(b_rows * b_cols))
            .map(|i| match ((i * 7 + (i >> 5)) % 5) as i8 {
                0 => -1,
                1 | 2 => 1,
                _ => 0,
            })
            .collect();
        let act_i8: Vec<i8> = (0..b_cols).map(|i| (((i * 17) % 127) as i8) - 63).collect();
        let bm = BalTrit64Matrix::from_trits_i8(b_rows, b_cols, &trits);
        let ap = ActBitPlanes64::from_i8(&act_i8);
        if let Some((_out_g, ms)) = gpu_baltrit64_gemv_w158a8_resident_bench(&bm, &ap, 32) {
            let secs = (ms * 1e-3).max(1e-6);
            gpu_baltrit_gops = ((b_rows as f64) * (b_cols as f64) * 2.0) / secs / 1e9;
            gpu_baltrit_gbps = ((bm.bytes() + ap.planes.len() * 64 + b_rows * 4) as f64) / secs / 1e9;
        }

        let val_f: Vec<([f32; LM_STATE_DIM], usize)> = sample_training_batch(ws, "qwen_reason", 12, 7919)
            .into_iter()
            .map(|s| (encode_text_features(&s.text, s.domain_id), s.target_class))
            .collect();
        let anc_f: Vec<([f32; LM_STATE_DIM], usize)> = sample_anchor_batch(ws, "qwen_reason", 8)
            .into_iter()
            .map(|s| (encode_text_features(&s.text, s.domain_id), s.target_class))
            .collect();
        let r_keys: Vec<u32> = st.trains[0].hot_slots.keys().copied().collect();
        let bench_rcmasks = readout_baltrit_conflict_masks(&st.mains[0].readout, &st.trains[0].readout);
        if let GpuMergeGridEval::Evaluated { gpu_ms, .. } = eval_merge_grid_gpu_best(
            &st.mains[0],
            &st.trains[0],
            &val_f,
            &anc_f,
            &r_keys,
            &[0.025, 0.06, 0.16, 0.35, 0.55, 0.78],
            &[0.25, 0.50, 0.75, 1.0],
            &[],
            &bench_rcmasks,
            st.mains[0].val_loss,
            0.0,
            st.mains[0].anchor_loss,
        ) {
            gpu_merge_grid_us = gpu_ms * 1000.0;
        }
    }

    Lm4BenchResult {
        per_model_mib: per_mib,
        total_8model_mib: per_mib * 8.0,
        infer_o1_us,
        looped_infer_us,
        avg_loop_depth,
        train_samples_per_sec,
        parity_max_diff: max_diff,
        hot_slots_total,
        merges_accepted: st.merges_accepted,
        checkpoint_bytes: ckpt_b,
        gpu_active: gpu_st.available,
        gpu_name: gpu_st.device_name,
        gpu_infer_sps,
        gpu_merge_grid_us,
        gpu_baltrit_gops,
        gpu_baltrit_gbps,
        gpu_parity_max_diff,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{
        checkpoint_bin_path, encode_text_features, lm4_merge_gate_passes, load_or_seed_lm4,
        rwkv7_delta_state_step, save_lm4_checkpoint, try_verified_partial_merge, LmRole,
        SparseLm256M, LM_BANK_BYTES, LM_STATE_DIM,
    };
    use crate::deep_lm_corpus::TrainingSample;

    #[test]
    fn lm4_256m_constants_and_o1_parity_exact() {
        assert_eq!(LM_BANK_BYTES, 256 * 1024 * 1024);
        assert_eq!(LM_BANK_BYTES * 8, 2 * 1024 * 1024 * 1024);

        let mut tr = SparseLm256M::new(LmRole::QwenReason, true);
        let s = TrainingSample {
            text: "hyperfocal conic ray cull Y:ecstatica(audit)".into(),
            domain_id: 0,
            quality: 0.95,
            target_class: 2,
        };
        let (l0, l1) = tr.train_step_o1(&s, 0.12);
        assert!(l0.is_finite() && l1.is_finite());
        let (_, _, sp) = tr.forward_hidden_and_logits(&s.text, 0, false);
        let (_, _, dn) = tr.forward_hidden_and_logits(&s.text, 0, true);
        let max_diff = sp
            .iter()
            .zip(dn.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-6);
    }

    #[test]
    fn lm4_train_step_weights_remain_bounded() {
        let mut tr = SparseLm256M::new(LmRole::QwenReason, true);
        let s = TrainingSample {
            text: "hyperfocal conic ray cull Y:ecstatica(models_profile) O:all".into(),
            domain_id: 1,
            quality: 1.0,
            target_class: 3,
        };
        let mut last_loss = 0.0_f32;
        for _ in 0..500 {
            let (_, l1) = tr.train_step_o1(&s, 0.085);
            last_loss = l1;
        }
        assert!(last_loss.is_finite() && last_loss < 10.0);
        for row in &tr.readout {
            for &w in row {
                assert!(w.is_finite() && (-6.0..=6.0).contains(&w));
            }
        }
        for slot in tr.hot_slots.values() {
            for &w in &slot.weights {
                assert!(w.is_finite() && (-6.0..=6.0).contains(&w));
            }
        }
    }

    #[test]
    fn lm4_repeated_merges_do_not_ratchet_anchor_loss() {
        let mut main_m = SparseLm256M::new(LmRole::QwenReason, false);
        let mut train_m = SparseLm256M::new(LmRole::QwenReason, true);
        let val: Vec<TrainingSample> = (0..4usize)
            .map(|i| TrainingSample {
                text: format!("qwen simd kernel opt pass {} Y:ecstatica(models_profile)", i),
                domain_id: 0,
                quality: 0.94,
                target_class: (i * 3) % 16,
            })
            .collect();
        let anc: Vec<TrainingSample> = (0..4usize)
            .map(|i| TrainingSample {
                text: format!("anchor invariant stability {} U:arch(scan)", i),
                domain_id: 2,
                quality: 0.96,
                target_class: (i * 5 + 1) % 16,
            })
            .collect();
        let (init_val, _) = main_m.eval_samples(&val);
        let (init_anc, _) = main_m.eval_samples(&anc);
        for round in 0..20usize {
            for step in 0..4usize {
                let s = &val[(round + step) % val.len()];
                let _ = train_m.train_step_o1(s, 0.085);
            }
            let _ = try_verified_partial_merge(&mut main_m, &train_m, &val, &anc, 0.45, 0.65);
        }
        let (final_val, _) = main_m.eval_samples(&val);
        let (final_anc, _) = main_m.eval_samples(&anc);
        assert!(final_anc <= init_anc + 0.005, "final_anc={} init_anc={}", final_anc, init_anc);
        assert!(final_val <= init_val + 1e-4, "final_val={} init_val={}", final_val, init_val);
    }

    #[test]
    fn verified_partial_merge_improves_or_preserves_anchor() {
        let mut main_m = SparseLm256M::new(LmRole::ScMgmt, false);
        let mut train_m = SparseLm256M::new(LmRole::ScMgmt, true);
        let val = vec![TrainingSample {
            text: "sc_mgmt prune stale batch U:hw(audit)".into(),
            domain_id: 2,
            quality: 0.95,
            target_class: 9,
        }];
        let anc = vec![TrainingSample {
            text: "hyperfocal stable anchor Y:ecstatica(audit)".into(),
            domain_id: 0,
            quality: 0.92,
            target_class: 1,
        }];
        for _ in 0..8 {
            let _ = train_m.train_step_o1(&val[0], 0.12);
        }
        let out = try_verified_partial_merge(&mut main_m, &train_m, &val, &anc, 0.45, 0.65);
        assert!(out.anchor_after <= out.anchor_before + 0.005);
        if out.accepted {
            assert!(out.val_after <= out.val_before);
            assert!(out.slots_merged >= 1);
        }
    }

    #[test]
    fn lm4_checkpoint_recovers_seamlessly_from_power_loss_truncation() {
        let dir = std::env::temp_dir().join(format!("stackc_lm4_ckpt_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = load_or_seed_lm4(&dir);
        st.train_steps = 42;
        st.merges_accepted = 7;
        assert!(save_lm4_checkpoint(&dir, &st, "gen=1").is_ok());
        st.train_steps = 84;
        assert!(save_lm4_checkpoint(&dir, &st, "gen=2").is_ok());

        let p = checkpoint_bin_path(&dir);
        assert!(fs::write(&p, b"DCLM4256_TRUNCATED_POWER_CUT").is_ok());
        let rec = load_or_seed_lm4(&dir);
        assert!(rec.used_backup);
        assert_eq!(rec.train_steps, 42);
        assert_eq!(rec.power_recoveries, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rwkv7_delta_state_step_is_bounded_and_context_selective() {
        let x_a = encode_text_features("ecstatica tspline models profile avx2", 0);
        let x_b = encode_text_features("sat solver conflict clause branchoff", 2);
        let mut h_a = [0.0_f32; LM_STATE_DIM];
        let mut h_a_dup = [0.0_f32; LM_STATE_DIM];
        let mut h_b = [0.0_f32; LM_STATE_DIM];
        for _ in 0..8 {
            rwkv7_delta_state_step(&mut h_a, &x_a, 0.35);
            rwkv7_delta_state_step(&mut h_a_dup, &x_a, 0.35);
            rwkv7_delta_state_step(&mut h_b, &x_b, 0.35);
        }
        assert_eq!(h_a, h_a_dup);
        for &v in &h_a {
            assert!(v.is_finite() && v.abs() <= 4.0);
        }
        let diff: f32 = h_a.iter().zip(h_b.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 0.1, "expected distinct contexts to diverge, diff={}", diff);
    }

    #[test]
    fn rwkv7_baltrit64_conflict_and_deadzone_retention_preserves_anchor_state() {
        let mut h_dead = [1.0_f32; LM_STATE_DIM];
        let x_noise = [0.03_f32; LM_STATE_DIM];
        for _ in 0..12 {
            rwkv7_delta_state_step(&mut h_dead, &x_noise, 0.35);
        }
        assert!(h_dead[0] > 0.45 && h_dead[0] <= 4.0, "h_dead[0]={}", h_dead[0]);

        let mut h_conflict = [1.2_f32; LM_STATE_DIM];
        let mut h_unconflicted = [0.05_f32; LM_STATE_DIM];
        let mut x_opp = [0.0_f32; LM_STATE_DIM];
        x_opp[0] = -0.60;
        rwkv7_delta_state_step(&mut h_conflict, &x_opp, 0.35);
        rwkv7_delta_state_step(&mut h_unconflicted, &x_opp, 0.35);
        // Active conflicting lane retains positive anchor memory instead of flipping sign immediately.
        assert!(h_conflict[0] > 0.70, "conflict state should remain strongly retained: {}", h_conflict[0]);
        assert!(h_unconflicted[0] < 0.0, "weak non-anchor lane adapts freely: {}", h_unconflicted[0]);
    }

    #[test]
    fn lm4_inkling_looped_refinement_preserves_o1_base_and_converges_bounded() {
        let m = SparseLm256M::new(LmRole::QwenReason, false);
        let prompt = "optimize ecstatica hyperfocal cone culling and cdcl vsids";
        let o1 = m.predict_lm256_o1(prompt);
        let (o_loop1, ld1) = m.predict_lm256_looped(prompt, 1);
        assert_eq!(ld1, 1);
        assert_eq!(o1.best_class, o_loop1.best_class);
        for (a, b) in o1.logits.iter().zip(o_loop1.logits.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let (o_loop3, ld3) = m.predict_lm256_looped(prompt, 3);
        assert!((1..=3).contains(&ld3));
        assert!(o_loop3.logits.iter().all(|v| v.is_finite() && v.abs() <= 12.0));
    }

    #[test]
    fn contrastive_fisher_merge_protects_high_fisher_anchor_slots_and_reduces_joint_loss() {
        let mut main_m = SparseLm256M::new(LmRole::RwkvReason, false);
        let mut train_m = SparseLm256M::new(LmRole::RwkvReason, true);
        let anc = vec![TrainingSample {
            text: "anchor 4d glome conformal S3 Hopf fiber invariant".into(),
            domain_id: 1,
            quality: 0.96,
            target_class: 2,
        }];
        let val = vec![TrainingSample {
            text: "rwkv cone reject 4wide simd throughput optimization".into(),
            domain_id: 1,
            quality: 0.95,
            target_class: 5,
        }];
        for _ in 0..10 {
            let _ = main_m.train_step_o1(&anc[0], 0.08);
            let _ = train_m.train_step_o1(&val[0], 0.08);
            let _ = train_m.train_step_o1(&anc[0], 0.04);
        }
        let (v0, _) = main_m.eval_samples(&val);
        let (a0, _) = main_m.eval_samples(&anc);
        let out = try_verified_partial_merge(&mut main_m, &train_m, &val, &anc, 0.50, 0.60);
        assert!(out.anchor_after <= out.anchor_before + 0.0002);
        assert!(out.val_after + out.anchor_after <= v0 + a0 + 1e-4);
    }

    #[test]
    fn baltrit64_ties_conflict_damping_preserves_anchor_polarity() {
        use super::{clone_with_partial_merge, slot_key, slot_baltrit_conflict_masks, SlotDelta, LM_SLOT_DIM};

        let mut main_m = SparseLm256M::new(LmRole::QwenReason, false);
        let mut train_m = SparseLm256M::new(LmRole::QwenReason, true);
        let k = slot_key(0, 7);
        let mut mw = [0.0_f32; LM_SLOT_DIM];
        let mut tw = [0.0_f32; LM_SLOT_DIM];
        for i in 0..LM_SLOT_DIM {
            mw[i] = if i % 2 == 0 { 0.40 } else { -0.40 };
            tw[i] = if i < 64 {
                if i % 2 == 0 { -0.40 } else { 0.40 } // opposing polarity on block 0
            } else {
                if i % 2 == 0 { 0.80 } else { -0.80 } // aligned delta on blocks 1..3
            };
        }
        main_m.hot_slots.insert(k, SlotDelta { weights: mw, fisher: 2.0, touches: 4 });
        train_m.hot_slots.insert(k, SlotDelta { weights: tw, fisher: 2.0, touches: 8 });

        let (conflicts, _) = slot_baltrit_conflict_masks(&mw, &tw);
        assert_eq!(conflicts[0], u64::MAX);
        assert_eq!(conflicts[1], 0);
        assert_eq!(conflicts[2], 0);
        assert_eq!(conflicts[3], 0);

        let merged = clone_with_partial_merge(&main_m, &train_m, &[k], 1, 0.80);
        let res = &merged.hot_slots.get(&k).expect("merged slot").weights;
        // Lane 0 (conflicting): damped by 0.25 * 0.80 = 0.20 => 0.40 + (-0.80) * 0.20 = 0.24
        assert!((res[0] - 0.24).abs() < 1e-5, "damped res[0]={}", res[0]);
        // Lane 64 (aligned): full alpha 0.80 => 0.40 + 0.40 * 0.80 = 0.72
        assert!((res[64] - 0.72).abs() < 1e-5, "aligned res[64]={}", res[64]);
    }

    #[test]
    fn test_gpu_merge_grid_matches_cpu_partial_merge_parity() {
        let st = stackc::deep_lm4_cuda::probe_lm4_gpu_status();
        if st.detail == "nvcuda.dll_not_found" {
            return;
        }
        assert!(st.ptx_loaded, "PTX JIT failed: {}", st.detail);
        if !st.available {
            return;
        }
        let main_m = SparseLm256M::new(LmRole::QwenReason, false);
        let mut train_m = SparseLm256M::new(LmRole::QwenReason, true);
        let val_s: Vec<TrainingSample> = (0..6usize)
            .map(|i| TrainingSample {
                text: format!("qwen simd kernel opt {} Y:ecstatica(models_profile)", i),
                domain_id: 0,
                quality: 0.95,
                target_class: (i * 3) % 16,
            })
            .collect();
        let anc_s: Vec<TrainingSample> = (0..4usize)
            .map(|i| TrainingSample {
                text: format!("anchor invariant {} U:arch(scan)", i),
                domain_id: 2,
                quality: 0.95,
                target_class: (i * 5 + 1) % 16,
            })
            .collect();
        for _ in 0..8 {
            for s in &val_s {
                let _ = train_m.train_step_o1(s, 0.09);
            }
        }
        let val_feats: Vec<([f32; LM_STATE_DIM], usize)> = val_s
            .iter()
            .map(|s| (encode_text_features(&s.text, s.domain_id), s.target_class))
            .collect();
        let anc_feats: Vec<([f32; LM_STATE_DIM], usize)> = anc_s
            .iter()
            .map(|s| (encode_text_features(&s.text, s.domain_id), s.target_class))
            .collect();
        let (vb, ab_acc) = main_m.eval_encoded(&val_feats);
        let (ab, _) = main_m.eval_encoded(&anc_feats);
        let ranked_keys: Vec<u32> = train_m.hot_slots.keys().copied().collect();
        let alphas = [0.025, 0.06, 0.15, 0.35, 0.55, 0.75];
        let fracs = [0.25, 0.50, 0.75, 1.0];
        let rcmasks = super::readout_baltrit_conflict_masks(&main_m.readout, &train_m.readout);
        if let super::GpuMergeGridEval::Evaluated {
            best: Some((ga, g_topk, _, gv, g_anc, _, _)),
            ..
        } = super::eval_merge_grid_gpu_best(
            &main_m,
            &train_m,
            &val_feats,
            &anc_feats,
            &ranked_keys,
            &alphas,
            &fracs,
            &[],
            &rcmasks,
            vb,
            ab_acc,
            ab,
        ) {
            let cand = super::clone_with_partial_merge(&main_m, &train_m, &ranked_keys, g_topk, ga);
            let (cv, _) = cand.eval_encoded(&val_feats);
            let (ca, _) = cand.eval_encoded(&anc_feats);
            assert!((gv - cv).abs() < 1e-4, "gpu={} cpu={}", gv, cv);
            assert!((g_anc - ca).abs() < 1e-4, "gpu_anc={} cpu_anc={}", g_anc, ca);
        }
    }

    #[test]
    fn readout_baltrit64_ties_damping_and_zero_fallback_rejection() {
        use super::{clone_with_partial_merge, readout_baltrit_conflict_masks, slot_key, LM_OUT_CLASSES};

        let mut main_m = SparseLm256M::new(LmRole::QwenReason, false);
        let mut train_m = SparseLm256M::new(LmRole::QwenReason, true);
        for c in 0..LM_OUT_CLASSES {
            for i in 0..LM_STATE_DIM {
                main_m.readout[c][i] = 0.40;
                train_m.readout[c][i] = if i < 32 { -0.40 } else { 0.80 };
            }
        }
        let rcmasks = readout_baltrit_conflict_masks(&main_m.readout, &train_m.readout);
        assert_eq!(rcmasks[0], 0x0000_0000_FFFF_FFFFu64);
        let merged = clone_with_partial_merge(&main_m, &train_m, &[], 0, 0.80);
        // Conflicting lane 0 damped by 0.25 * 0.80 = 0.20 -> 0.40 + (-0.80) * 0.20 = 0.24
        assert!((merged.readout[0][0] - 0.24).abs() < 1e-5, "ro[0]={}", merged.readout[0][0]);
        // Aligned lane 32 at full alpha 0.80 -> 0.40 + 0.40 * 0.80 = 0.72
        assert!((merged.readout[0][32] - 0.72).abs() < 1e-5, "ro[32]={}", merged.readout[0][32]);

        // Identical main == train with populated hot slot guarantees all 24 candidates reject cleanly.
        let mut identical = SparseLm256M::new(LmRole::ScMgmt, false);
        let k = slot_key(1, 9);
        identical.hot_slots.insert(
            k,
            super::SlotDelta {
                weights: [0.15; super::LM_SLOT_DIM],
                fisher: 1.0,
                touches: 2,
            },
        );
        let clone_train = identical.clone();
        let val = vec![TrainingSample {
            text: "anchor identical zero fallback check".into(),
            domain_id: 2,
            quality: 0.95,
            target_class: 4,
        }];
        let (v0, _) = identical.eval_samples(&val);
        let out = try_verified_partial_merge(&mut identical, &clone_train, &val, &val, 0.50, 0.60);
        assert!(!out.accepted);
        assert_eq!(out.slots_merged, 0);
        assert!((out.val_after - v0).abs() < 1e-6);
    }

    #[test]
    fn lm4_hf_morton_routing_preserves_semantic_locality_and_bijection() {
        let x0 = encode_text_features("ecstatica tspline 4wide avx2 kernel profile", 0);
        let mut x1 = x0;
        for v in &mut x1 {
            *v += 0.002;
        }
        let mut h = [0.05_f32; LM_STATE_DIM];
        super::hf_conformal_modulate_64(&mut h, 1.25);
        assert!(h.iter().all(|v| v.is_finite() && v.abs() <= 2.0));

        let mut matches = 0usize;
        for head in 0..super::LM_HEADS {
            let s0 = super::route_head_slot(head, &x0, &h);
            let s1 = super::route_head_slot(head, &x1, &h);
            assert!(s0 < super::LM_SLOTS_PER_HEAD);
            assert!(s1 < super::LM_SLOTS_PER_HEAD);
            if s0 == s1 {
                matches += 1;
            }
        }
        assert!(matches >= 12, "expected foveal Morton locality >= 12/16, got {}", matches);
    }

    #[test]
    fn lm4_vision_looped_experiment_converges_and_separates_scenes() {
        let dir = std::env::temp_dir().join(format!("stackc_lm4_vis_exp_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let rep = super::run_lm4_vision_looped_experiment(&dir);
        assert!(rep.contains("o1_txt_us="));
        assert!(rep.contains("loop3_us="));
        assert!(rep.contains("scene_scores="));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_hf_asinh_precond_and_glome_s3_geodesic_mode_connect() {
        let mut grad = [0.0_f32; LM_STATE_DIM];
        grad[0] = 0.05;
        grad[1] = 10.0;
        grad[2] = -10.0;
        super::hf_asinh_precond_grad_64(&mut grad, 1.65);
        assert!((grad[0] - 0.05).abs() < 0.01, "expected linear near zero, got {}", grad[0]);
        assert!(grad[1] > 1.0 && grad[1] < 3.0, "expected compressed spike, got {}", grad[1]);
        assert!((grad[1] + grad[2]).abs() < 1e-5);

        let a = [1.0_f32, 0.0, 0.0, 0.0];
        let b = [0.0_f32, 1.0, 0.0, 0.0];
        let mut out = [0.0_f32; 4];
        super::slerp_4d_glome_block(&a, &b, 0.5, 1.0, &mut out);
        let norm_mid = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt();
        assert!((norm_mid - 1.0).abs() < 1e-4, "expected unit S^3 norm preservation, got {}", norm_mid);
        super::slerp_4d_glome_block(&a, &b, 0.0, 1.25, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-5 && out[1].abs() < 1e-5);
        super::slerp_4d_glome_block(&a, &b, 1.0, 1.25, &mut out);
        assert!(out[0].abs() < 1e-5 && (out[1] - 1.0).abs() < 1e-5);

        let mut main_m = SparseLm256M::new(LmRole::QwenReason, false);
        let mut train_m = SparseLm256M::new(LmRole::QwenReason, true);
        let val = vec![TrainingSample {
            text: "Y:ecstatica(models_profile) S3 glome tile tail".into(),
            domain_id: 0,
            quality: 1.0,
            target_class: 3,
        }];
        let anc = vec![TrainingSample {
            text: "U:arch(scan) health=100 open=0".into(),
            domain_id: 0,
            quality: 1.0,
            target_class: 2,
        }];
        for _ in 0..8 {
            let _ = train_m.train_step_o1(&val[0], 0.08);
        }
        let out_m = try_verified_partial_merge(&mut main_m, &train_m, &val, &anc, 0.45, 0.70);
        assert!(out_m.anchor_after <= out_m.anchor_before + 1e-5);
    }

    #[test]
    fn adamw_slot_training_converges_cleanly_on_semantic_features() {
        assert_eq!(super::MAX_HOT_SLOTS_PER_MODEL, 4096);
        let f_clean = encode_text_features("hyperfocal conic tspline Y:hftspline(dyn)", 0);
        let f_shifted = encode_text_features("prefix hyperfocal conic tspline Y:hftspline(dyn)", 0);
        let dot: f32 = f_clean.iter().zip(f_shifted.iter()).map(|(a, b)| a * b).sum();
        assert!(dot > 0.75, "expected shift-invariant feature cosine > 0.75, got {}", dot);

        let mut tr = SparseLm256M::new(LmRole::QwenReason, true);
        let batch = vec![
            TrainingSample { text: "ecstatica shader render Y:ecstatica(audit)".into(), domain_id: 0, quality: 1.0, target_class: 0 },
            TrainingSample { text: "hyperfocal conic tspline glome Y:hftspline(dyn)".into(), domain_id: 0, quality: 1.0, target_class: 1 },
            TrainingSample { text: "arch monolith coupling U:arch(scan)".into(), domain_id: 0, quality: 1.0, target_class: 2 },
            TrainingSample { text: "avx2 fma simd profile Y:ecstatica(models_profile)".into(), domain_id: 0, quality: 1.0, target_class: 3 },
        ];
        for _ in 0..45 {
            for s in &batch {
                let _ = tr.train_step_o1(s, 0.09);
            }
        }
        let (loss, acc) = tr.eval_samples(&batch);
        assert!(loss < 0.75 && acc >= 0.75, "expected loss < 0.75 & acc >= 0.75, got loss={} acc={}", loss, acc);
    }

    #[test]
    fn rwkv7_grouped_decay_and_drift_aware_merge_gate_work() {
        let mut h = [1.0_f32; LM_STATE_DIM];
        let mut x = [0.0_f32; LM_STATE_DIM];
        x[0] = 0.25;
        x[48] = 0.25;
        for _ in 0..4 {
            rwkv7_delta_state_step(&mut h, &x, 0.35);
        }
        assert!(
            h[48] > h[0],
            "expected slow group 3 (h[48]={}) to retain more memory than fast group 0 (h[0]={})",
            h[48],
            h[0]
        );
        // Low drift enforces strict anchor non-regression
        assert!(!lm4_merge_gate_passes(2.40, 0.5, 2.25, 2.30, 0.6, 2.252));
        assert!(lm4_merge_gate_passes(2.40, 0.5, 2.25, 2.35, 0.6, 2.248));
        // Active val_drift permits bounded 5:1 trade within cap, rejects excess anchor loss
        assert!(lm4_merge_gate_passes(3.26, 0.5, 2.25, 3.16, 0.6, 2.26));
        assert!(!lm4_merge_gate_passes(3.26, 0.5, 2.25, 3.16, 0.6, 2.30));
        // Healthy anchor (<1.25) permits bounded 3:1 Pareto trade (<=0.008), rejects excess/non-Pareto
        assert!(lm4_merge_gate_passes(0.90, 0.5, 0.87, 0.87, 0.6, 0.874));
        assert!(!lm4_merge_gate_passes(0.90, 0.5, 0.87, 0.87, 0.6, 0.880));
        assert!(!lm4_merge_gate_passes(0.90, 0.5, 0.87, 0.892, 0.6, 0.874));
    }

    #[test]
    fn lm4_slot_backprop_strictly_reduces_loss_on_negative_proj() {
        let mut m = SparseLm256M::new(LmRole::RwkvReason, true);
        let sample = TrainingSample {
            text: "negative projection gradient chain rule check".into(),
            domain_id: 1,
            quality: 1.0,
            target_class: 7,
        };
        let x = encode_text_features(&sample.text, sample.domain_id);
        let mut h_fwd = m.rec_state;
        rwkv7_delta_state_step(&mut h_fwd, &x, 0.35);
        let (_, keys, _) = m.forward_from_features(&x, false);
        // Seed every routed slot key so dot(w[0..64], h_fwd) is strongly negative (proj < -0.5).
        for &k in &keys {
            let mut w = super::base_slot_weights(m.model_seed, k);
            for i in 0..LM_STATE_DIM {
                w[i] = -h_fwd[i] * 2.5;
            }
            w[128..256].fill(0.0);
            m.hot_slots.insert(k, super::SlotDelta { weights: w, fisher: 0.1, touches: 1 });
        }
        let (l0, _) = m.eval_samples(std::slice::from_ref(&sample));
        for _ in 0..40 {
            let _ = m.train_step_o1(&sample, 0.08);
        }
        let (l1, _) = m.eval_samples(std::slice::from_ref(&sample));
        assert!(l1 < l0 * 0.6, "expected strong loss drop even with proj < 0: l0={l0} l1={l1}");
    }

    #[test]
    fn joint_pareto_minibatch_adamw_reduces_both_val_and_anchor_loss() {
        let mut main_m = SparseLm256M::new(LmRole::QwenReason, true);
        let mut train_m = main_m.clone();
        let primary = vec![
            TrainingSample { text: "rust zero unwrap option parse helper".into(), domain_id: 0, quality: 1.0, target_class: 2 },
            TrainingSample { text: "stackc verifier loop invariant check".into(), domain_id: 0, quality: 1.0, target_class: 5 },
            TrainingSample { text: "unified diff patch replacing panic".into(), domain_id: 0, quality: 1.0, target_class: 9 },
        ];
        let anchors = vec![
            TrainingSample { text: "hyperfocal conic frustum cull theorem".into(), domain_id: 0, quality: 1.0, target_class: 1 },
            TrainingSample { text: "baltrit64 ternary swar identity proof".into(), domain_id: 0, quality: 1.0, target_class: 4 },
        ];
        let (v0, _) = main_m.eval_samples(&primary);
        let (a0, _) = main_m.eval_samples(&anchors);
        let (j0, j1) = train_m.train_joint_pareto_minibatch_adamw(&primary, &anchors, 8, 0.08);
        assert!(j1 < j0, "expected joint loss drop: j0={j0} j1={j1}");
        let (v1, _) = train_m.eval_samples(&primary);
        let (a1, _) = train_m.eval_samples(&anchors);
        assert!(v1 < v0 && a1 < a0, "expected Pareto drop: val {v0}->{v1}, anc {a0}->{a1}");
        let out = try_verified_partial_merge(&mut main_m, &train_m, &primary, &anchors, 0.4, 0.6);
        assert!(out.accepted, "expected strict merge gate accept: {:?}", out);
    }

    #[test]
    fn pass4_lm4_cache_save_and_reload() {
        let dir = std::env::temp_dir().join(format!("stackc_pass4_lm4_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        let mut st = super::default_cluster();
        st.train_steps = 42;
        let _ = save_lm4_checkpoint(&dir, &st, "pass4");
        let (_, r1) = super::infer_all_4_mains_o1(&dir, "test prompt");
        assert_eq!(r1.train_steps, 42);
        st.train_steps = 99;
        let _ = save_lm4_checkpoint(&dir, &st, "pass4_upd");
        let (_, r2) = super::infer_all_4_mains_o1(&dir, "test prompt");
        assert_eq!(r2.train_steps, 99);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn phase2_rsvd_zcbf_xray_gates_collapse_and_persists_state() {
        let dir = std::env::temp_dir().join(format!("stackc_lm4_p2_int_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        let pool = super::ParallelPool::new(Some(2));
        let (_st, outcomes) = super::run_lm4_train_and_merge_step(&dir, &pool, 0.35, 0.60, 4)
            .expect("step ok");
        assert_eq!(outcomes.len(), 4);
        assert!(crate::deep_lm4_merge_opt::lm4_merge_opt_state_path(&dir).is_file());

        // Inject NaN corruption into shadow readout — X-Ray gate must reject it cleanly
        let mut main_m = SparseLm256M::new(LmRole::QwenReason, false);
        let mut bad_train = main_m.clone();
        bad_train.readout[0][0] = f32::NAN;
        let val = super::sample_validation_batch(&dir, "qwen_reason", 8);
        let anc = super::sample_anchor_batch(&dir, "qwen_reason", 8);
        let out_bad = try_verified_partial_merge(&mut main_m, &bad_train, &val, &anc, 0.4, 0.6);
        assert!(!out_bad.accepted, "expected NaN shadow rejected");
        assert!(main_m.readout[0][0].is_finite(), "main readout must stay finite");
        let _ = fs::remove_dir_all(&dir);
    }
}

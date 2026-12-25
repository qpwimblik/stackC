//! Deep Calc Language Model Fleet Optimality Engine (`fan_out = 4`, `cycles = 0`):
//! 1. **Wave-Batched Fleet Scheduler (`InklingWaveQueue`)**: Accumulates heavy non-interactive
//!    Inkling tasks during Wave A (`rwkv7:3b` + `4x256M` GPU warm) and drains them back-to-back
//!    in Wave B with a single model load/unload cycle.
//! 2. **Resident `BalTrit64 W1.58A8` GPU Student Router (`BalTritStudentRouter`)**: Ternary
//!    distilled micro-router running on RTX 4050 CUDA (`lm4_baltrit64_w158a8_kernel`) with exact
//!    bit-identical CPU fallback (`baltrit64_gemv_w158a8_rows`).
//! 3. **Contrastive RLVR Trajectory Ledger (`RlvrLedger`)**: Stores verifier-confirmed
//!    `sc_top_runs` execution wins & rejections as bounded offline/online RLVR training signal.

use std::fs;
use std::path::{Path, PathBuf};

use stackc::altbt_swar::{
    baltrit64_gemv_w158a8_rows, baltrit64_text_signature, ActBitPlanes64, BalTrit64,
    BalTrit64Matrix,
};
use crate::deep_alpha_evolve_tools::{
    query_desktop_ai_opt, unload_ollama_model, DesktopAiStatus,
};
use stackc::deep_io::{now_secs, read_text_with_backup, sanitize_field, write_durable_with_backup};
use stackc::deep_lm4_cuda::gpu_baltrit64_gemv_w158a8;

const WAVE_QUEUE_REL: &str = "target/deep_lm_vault/inkling_wave_queue.txt";
const RLVR_LEDGER_REL: &str = "target/deep_lm_vault/rlvr_pairs.txt";
const MAX_WAVE_QUEUE_ITEMS: usize = 32;
const MAX_RLVR_ENTRIES: usize = 256;
const RLVR_MAX_BYTES: usize = 60 * 1024;
pub const WAVE_B_TRIGGER_LEN: usize = 4;

fn fnv1a64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn encode_pipe_field(s: &str) -> String {
    sanitize_field(s).replace(['|', '\n', '\r'], " ").chars().take(480).collect()
}

// =============================================================================
// 1. Wave-Batched Fleet Scheduler (Wave A: RWKV-7 + LM4, Wave B: Batched Inkling)
// =============================================================================

#[derive(Clone, Debug)]
pub struct InklingWaveEntry {
    pub id_hex: String,
    pub kind: String,
    pub priority: u8,
    pub goal: String,
    pub prompt: String,
    pub ts: u64,
    pub trit_sig: BalTrit64,
}

#[derive(Clone, Debug, Default)]
pub struct InklingWaveQueue {
    pub drained_batches: usize,
    pub drained_items: usize,
    pub entries: Vec<InklingWaveEntry>,
}

fn wave_queue_path(ws: &Path) -> PathBuf {
    ws.join(WAVE_QUEUE_REL)
}

pub fn load_inkling_wave_queue(ws: &Path) -> InklingWaveQueue {
    let mut q = InklingWaveQueue::default();
    let Some((txt, _)) = read_text_with_backup(&wave_queue_path(ws), "IWQ1|") else {
        return q;
    };
    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("IWQ1|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "batches" => q.drained_batches = v.parse().unwrap_or(0),
                        "items" => q.drained_items = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("ITEM|") {
            let mut item = InklingWaveEntry {
                id_hex: String::new(),
                kind: "plan".to_string(),
                priority: 5,
                goal: String::new(),
                prompt: String::new(),
                ts: 0,
                trit_sig: BalTrit64::ZERO,
            };
            let (mut tp, mut tn) = (0u64, 0u64);
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "id" => item.id_hex = v.to_string(),
                        "kind" => item.kind = v.to_string(),
                        "prio" => item.priority = v.parse().unwrap_or(5),
                        "goal" => item.goal = v.to_string(),
                        "prompt" => item.prompt = v.to_string(),
                        "ts" => item.ts = v.parse().unwrap_or(0),
                        "tp" => tp = u64::from_str_radix(v, 16).unwrap_or(0),
                        "tn" => tn = u64::from_str_radix(v, 16).unwrap_or(0),
                        _ => {}
                    }
                }
            }
            item.trit_sig = BalTrit64::new(tp, tn);
            if !item.id_hex.is_empty() && !item.prompt.is_empty() {
                q.entries.push(item);
            }
        }
    }
    q
}

pub fn save_inkling_wave_queue(ws: &Path, q: &mut InklingWaveQueue) -> Result<(), String> {
    if q.entries.len() > MAX_WAVE_QUEUE_ITEMS {
        let drop_n = q.entries.len() - MAX_WAVE_QUEUE_ITEMS;
        q.entries.drain(0..drop_n);
    }
    let path = wave_queue_path(ws);
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
    }
    let mut lines = Vec::with_capacity(q.entries.len() + 2);
    lines.push(format!(
        "IWQ1|batches={}|items={}|queued={}",
        q.drained_batches,
        q.drained_items,
        q.entries.len()
    ));
    for e in &q.entries {
        lines.push(format!(
            "ITEM|id={}|kind={}|prio={}|ts={}|tp={:016x}|tn={:016x}|goal={}|prompt={}",
            encode_pipe_field(&e.id_hex),
            encode_pipe_field(&e.kind),
            e.priority,
            e.ts,
            e.trit_sig.pos,
            e.trit_sig.neg,
            encode_pipe_field(&e.goal),
            encode_pipe_field(&e.prompt)
        ));
    }
    write_durable_with_backup(&path, (lines.join("\n") + "\n").as_bytes())
}

/// Queues a heavy Inkling task unless an identical/near-duplicate task is already pending.
pub fn enqueue_inkling_wave_task(
    ws: &Path,
    kind: &str,
    goal: &str,
    prompt: &str,
    priority: u8,
) -> usize {
    let mut q = load_inkling_wave_queue(ws);
    let clean_goal = encode_pipe_field(goal);
    let clean_prompt = encode_pipe_field(prompt);
    let id_hex = format!("{:016x}", fnv1a64_bytes(format!("{}:{}", kind, clean_goal).as_bytes()));
    let sig = baltrit64_text_signature(&clean_goal.to_ascii_lowercase());
    let dup = q.entries.iter().any(|e| {
        e.id_hex == id_hex || (e.kind == kind && sig.active_count() >= 12 && e.trit_sig.cosine_f32(sig) >= 0.90)
    });
    if !dup && !clean_prompt.is_empty() {
        q.entries.push(InklingWaveEntry {
            id_hex,
            kind: kind.to_string(),
            priority,
            goal: clean_goal,
            prompt: clean_prompt,
            ts: now_secs(),
            trit_sig: sig,
        });
        let _ = save_inkling_wave_queue(ws, &mut q);
    }
    q.entries.len()
}

/// True when an immediate Wave-B Inkling run should execute instead of deferring to batch queue.
pub fn should_run_inkling_wave_b(ws: &Path, interactive: bool, priority: u8) -> bool {
    if interactive && priority >= 8 {
        return true;
    }
    load_inkling_wave_queue(ws).entries.len() >= WAVE_B_TRIGGER_LEN
}

/// Drains up to `max_items` queued Inkling tasks in one back-to-back Wave B burst, returning `(goal, response)` pairs.
pub fn drain_inkling_wave_b(
    ws: &Path,
    ai: &DesktopAiStatus,
    num_threads: usize,
    num_gpu: i32,
    num_batch: usize,
    num_ctx: usize,
    max_items: usize,
) -> Vec<(String, String)> {
    let Some(ref ink_model) = ai.inkling_model else {
        return Vec::new();
    };
    if !ai.reachable {
        return Vec::new();
    }
    let mut q = load_inkling_wave_queue(ws);
    if q.entries.is_empty() {
        return Vec::new();
    }
    if num_gpu != 0 {
        if let Some(ref rwkv) = ai.rwkv_model {
            let _ = unload_ollama_model(rwkv);
        }
    } else {
        let _ = crate::deep_inkling_cpu_opt::pin_ollama_cpu_runners_to_pcores_default();
    }
    let eff_threads = if num_gpu == 0 {
        num_threads.clamp(2, 4)
    } else {
        num_threads
    };
    let eff_batch = if num_gpu == 0 {
        num_batch.clamp(256, 512)
    } else {
        num_batch
    };
    let take_n = max_items.clamp(1, q.entries.len());
    let batch: Vec<InklingWaveEntry> = q.entries.drain(0..take_n).collect();
    let mut out = Vec::with_capacity(batch.len());
    for (idx, item) in batch.iter().enumerate() {
        let is_last = idx + 1 == batch.len();
        let ka = if is_last { "0" } else { "2m" };
        let eff_prompt = if item.prompt.contains(crate::deep_inkling_cpu_opt::INKLING_DYNAMIC_DELIM) {
            item.prompt.clone()
        } else {
            format!(
                "{}{}{}",
                crate::deep_inkling_cpu_opt::INKLING_STATIC_SYSTEM_BASE,
                crate::deep_inkling_cpu_opt::INKLING_DYNAMIC_DELIM,
                item.prompt
            )
        };
        if let Ok(resp) = query_desktop_ai_opt(
            ink_model,
            &eff_prompt,
            140,
            75,
            ka,
            false,
            eff_threads,
            num_gpu,
            eff_batch,
            num_ctx.clamp(1024, 3072),
        ) {
            out.push((item.goal.clone(), resp));
        }
    }
    q.drained_batches = q.drained_batches.saturating_add(1);
    q.drained_items = q.drained_items.saturating_add(out.len());
    let _ = save_inkling_wave_queue(ws, &mut q);
    out
}

// =============================================================================
// 2. Contrastive RLVR Trajectory Ledger
// =============================================================================

#[derive(Clone, Debug)]
pub struct RlvrEntry {
    pub key_hash: String,
    pub domain_id: usize,
    pub target_class: usize,
    pub reward_delta: f32,
    pub goal: String,
    pub winning_ops: String,
    pub rejected_ops: String,
    pub ts: u64,
    pub trit_sig: BalTrit64,
}

#[derive(Clone, Debug, Default)]
pub struct RlvrLedger {
    pub verified_wins: usize,
    pub entries: Vec<RlvrEntry>,
}

fn rlvr_ledger_path(ws: &Path) -> PathBuf {
    ws.join(RLVR_LEDGER_REL)
}

pub fn load_rlvr_ledger(ws: &Path) -> RlvrLedger {
    let mut st = RlvrLedger::default();
    let Some((txt, _)) = read_text_with_backup(&rlvr_ledger_path(ws), "RLVR1|") else {
        return st;
    };
    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("RLVR1|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    if k == "wins" {
                        st.verified_wins = v.parse().unwrap_or(0);
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("PAIR|") {
            let mut e = RlvrEntry {
                key_hash: String::new(),
                domain_id: 0,
                target_class: 0,
                reward_delta: 0.0,
                goal: String::new(),
                winning_ops: String::new(),
                rejected_ops: String::new(),
                ts: 0,
                trit_sig: BalTrit64::ZERO,
            };
            let (mut tp, mut tn) = (0u64, 0u64);
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "h" => e.key_hash = v.to_string(),
                        "dom" => e.domain_id = v.parse().unwrap_or(0),
                        "cls" => e.target_class = v.parse().unwrap_or(0),
                        "rew" => e.reward_delta = v.parse().unwrap_or(0.0),
                        "goal" => e.goal = v.to_string(),
                        "win" => e.winning_ops = v.to_string(),
                        "rej" => e.rejected_ops = v.to_string(),
                        "ts" => e.ts = v.parse().unwrap_or(0),
                        "tp" => tp = u64::from_str_radix(v, 16).unwrap_or(0),
                        "tn" => tn = u64::from_str_radix(v, 16).unwrap_or(0),
                        _ => {}
                    }
                }
            }
            e.trit_sig = BalTrit64::new(tp, tn);
            if !e.key_hash.is_empty() && !e.winning_ops.is_empty() {
                st.entries.push(e);
            }
        }
    }
    st
}

fn render_rlvr_ledger(st: &RlvrLedger) -> String {
    let mut lines = Vec::with_capacity(st.entries.len() + 2);
    lines.push(format!("RLVR1|wins={}|n={}", st.verified_wins, st.entries.len()));
    for e in &st.entries {
        lines.push(format!(
            "PAIR|h={}|dom={}|cls={}|rew={:.3}|ts={}|tp={:016x}|tn={:016x}|goal={}|win={}|rej={}",
            encode_pipe_field(&e.key_hash),
            e.domain_id,
            e.target_class,
            e.reward_delta,
            e.ts,
            e.trit_sig.pos,
            e.trit_sig.neg,
            encode_pipe_field(&e.goal),
            encode_pipe_field(&e.winning_ops),
            encode_pipe_field(&e.rejected_ops)
        ));
    }
    lines.join("\n") + "\n"
}

pub fn save_rlvr_ledger(ws: &Path, st: &mut RlvrLedger) -> Result<(), String> {
    if st.entries.len() > MAX_RLVR_ENTRIES {
        let drop_n = st.entries.len() - MAX_RLVR_ENTRIES;
        st.entries.drain(0..drop_n);
    }
    let path = rlvr_ledger_path(ws);
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
    }
    let mut txt = render_rlvr_ledger(st);
    while !st.entries.is_empty() && txt.len() > RLVR_MAX_BYTES {
        st.entries.remove(0);
        txt = render_rlvr_ledger(st);
    }
    write_durable_with_backup(&path, txt.as_bytes())
}

/// Records a verifier-checked `sc_top_runs` trajectory into the bounded contrastive RLVR ledger.
pub fn record_rlvr_trajectory(
    ws: &Path,
    goal: &str,
    domain_id: usize,
    target_class: usize,
    winning_ops: &[String],
    rejected_ops: &[String],
    reward_delta: f32,
) {
    if winning_ops.is_empty() || !reward_delta.is_finite() {
        return;
    }
    let clean_goal = encode_pipe_field(goal);
    let low_goal = clean_goal.to_ascii_lowercase();
    let key_hash = format!("{:016x}", fnv1a64_bytes(low_goal.as_bytes()));
    let sig = baltrit64_text_signature(&low_goal);
    let win_s = winning_ops.join(";; ");
    let rej_s = if rejected_ops.is_empty() {
        "none".to_string()
    } else {
        rejected_ops.join(";; ")
    };

    let mut st = load_rlvr_ledger(ws);
    if reward_delta > 0.0 {
        st.verified_wins = st.verified_wins.saturating_add(1);
    }
    st.entries.retain(|e| e.key_hash != key_hash);
    st.entries.push(RlvrEntry {
        key_hash,
        domain_id: domain_id % 4,
        target_class: target_class % 16,
        reward_delta: reward_delta.clamp(-1.0, 2.0),
        goal: clean_goal,
        winning_ops: encode_pipe_field(&win_s),
        rejected_ops: encode_pipe_field(&rej_s),
        ts: now_secs(),
        trit_sig: sig,
    });
    let _ = save_rlvr_ledger(ws, &mut st);
}

/// Fast Tier-0.5 lookup over verifier-confirmed RLVR trajectories via `BalTrit64` POPCNT similarity.
pub fn lookup_verified_rlvr_ops(
    ws: &Path,
    goal: &str,
    query_sig: BalTrit64,
) -> Option<(Vec<String>, f32)> {
    let st = load_rlvr_ledger(ws);
    let low = encode_pipe_field(goal).to_ascii_lowercase();
    let key_hash = format!("{:016x}", fnv1a64_bytes(low.as_bytes()));

    let mut best: Option<(&RlvrEntry, f32)> = None;
    for e in st.entries.iter().rev() {
        if e.reward_delta <= 0.0 {
            continue;
        }
        if e.key_hash == key_hash {
            let ops = parse_ops_field(&e.winning_ops);
            if !ops.is_empty() {
                return Some((ops, 1.0));
            }
        }
        if query_sig.active_count() >= 10 && e.trit_sig.active_count() >= 10 {
            let cos = query_sig.cosine_f32(e.trit_sig);
            let conf = query_sig.sign_conflict_mask(e.trit_sig).count_ones();
            if conf <= 1 && cos >= 0.84 && best.as_ref().map_or(true, |b| cos > b.1) {
                best = Some((e, cos));
            }
        }
    }
    best.and_then(|(e, s)| {
        let ops = parse_ops_field(&e.winning_ops);
        if ops.is_empty() { None } else { Some((ops, s)) }
    })
}

fn parse_ops_field(raw: &str) -> Vec<String> {
    raw.split(";;")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Returns up to `limit` positive RLVR training examples `(text, target_class, quality)` for LM4.
pub fn sample_rlvr_training_samples(
    ws: &Path,
    domain_id: usize,
    limit: usize,
) -> Vec<(String, usize, f32)> {
    let st = load_rlvr_ledger(ws);
    let mut out = Vec::with_capacity(limit);
    for e in st.entries.iter().rev() {
        if out.len() >= limit {
            break;
        }
        if e.domain_id == (domain_id % 4) && e.reward_delta > 0.0 {
            out.push((
                format!("{} -> {}", e.goal, e.winning_ops),
                e.target_class % 16,
                (0.92 + e.reward_delta * 0.06).clamp(0.85, 0.99),
            ));
        }
    }
    out
}

// =============================================================================
// 3. Resident BalTrit64 W1.58A8 GPU/CPU Student Router
// =============================================================================

#[derive(Clone, Debug)]
pub struct BalTritStudentRouter {
    pub mat: BalTrit64Matrix,
    pub scales: Vec<f32>,
}

impl BalTritStudentRouter {
    /// Distills a 16x64 1.58-bit `BalTrit64` student directly from `4x256M` readout + domain hints.
    pub fn distill_from_readout(readout: &[[f32; 64]; 16]) -> Self {
        let mut trits = vec![0i8; 16 * 64];
        let mut scales = vec![1.0_f32; 16];
        for (c, row) in readout.iter().enumerate() {
            let max_abs = row.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            let thresh = (max_abs * 0.22).max(0.01);
            let mut active = 0usize;
            let mut sum_abs = 0.0_f32;
            for (j, &w) in row.iter().enumerate() {
                let t = if w > thresh {
                    1i8
                } else if w < -thresh {
                    -1i8
                } else {
                    0i8
                };
                trits[c * 64 + j] = t;
                if t != 0 {
                    active += 1;
                    sum_abs += w.abs();
                }
            }
            scales[c] = if active > 0 { sum_abs / (active as f32) } else { 0.05 };
        }
        Self {
            mat: BalTrit64Matrix::from_trits_i8(16, 64, &trits),
            scales,
        }
    }

    /// Evaluates W1.58A8 ternary inference on RTX 4050 CUDA when available, else bit-exact CPU SIMD.
    /// Returns `(best_class, confidence, used_gpu)`.
    pub fn predict_fast(&self, feat64: &[f32; 64], use_gpu: bool) -> (usize, f32, bool) {
        let max_abs = feat64.iter().map(|v| v.abs()).fold(1e-5_f32, f32::max);
        let q_scale = 120.0 / max_abs;
        let mut x_i8 = [0i8; 64];
        for (i, &v) in feat64.iter().enumerate() {
            x_i8[i] = (v * q_scale).round().clamp(-127.0, 127.0) as i8;
        }
        let act = ActBitPlanes64::from_i8(&x_i8);
        let (acc_i32, ran_gpu) = if use_gpu {
            if let Some((g_out, _ms)) = gpu_baltrit64_gemv_w158a8(&self.mat, &act) {
                (g_out, true)
            } else {
                let mut c_out = vec![0i32; 16];
                baltrit64_gemv_w158a8_rows(&self.mat, 0, 16, &act, &mut c_out);
                (c_out, false)
            }
        } else {
            let mut c_out = vec![0i32; 16];
            baltrit64_gemv_w158a8_rows(&self.mat, 0, 16, &act, &mut c_out);
            (c_out, false)
        };

        let mut logits = [0.0_f32; 16];
        let mut max_l = f32::NEG_INFINITY;
        for c in 0..16 {
            logits[c] = ((acc_i32[c] as f32) / q_scale) * self.scales[c];
            if logits[c] > max_l {
                max_l = logits[c];
            }
        }
        let mut sum_e = 0.0_f32;
        let mut best_c = 0usize;
        let mut best_e = 0.0_f32;
        for (c, &l) in logits.iter().enumerate() {
            let e = (l - max_l).clamp(-20.0, 20.0).exp();
            sum_e += e;
            if c == 0 || e > best_e {
                best_e = e;
                best_c = c;
            }
        }
        (best_c, (best_e / sum_e.max(1e-8)).clamp(0.0, 1.0), ran_gpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave_queue_dedup_and_rlvr_contrastive_roundtrip() {
        let dir = std::env::temp_dir().join(format!("stackc_fleet_opt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);

        assert!(!should_run_inkling_wave_b(&dir, false, 6));
        assert!(should_run_inkling_wave_b(&dir, true, 9));

        for i in 0..4usize {
            let n = enqueue_inkling_wave_task(
                &dir,
                "plan",
                &format!("unique goal hyperfocal kernel pass {}", i * 17),
                &format!("Goal: hyperfocal {}", i * 17),
                7,
            );
            assert!(n >= 1);
        }
        // Duplicate of same goal does not inflate queue
        let prev_n = load_inkling_wave_queue(&dir).entries.len();
        let after_n = enqueue_inkling_wave_task(
            &dir,
            "plan",
            "unique goal hyperfocal kernel pass 0",
            "Goal: hyperfocal 0",
            7,
        );
        assert_eq!(prev_n, after_n);

        // RLVR roundtrip + similarity lookup + corpus training feed
        record_rlvr_trajectory(
            &dir,
            "audit ecstatica tspline hyperfocal shaders",
            0,
            1,
            &["Y:hftspline(dyn)".to_string(), "Y:ecstatica(audit)".to_string()],
            &[],
            0.95,
        );
        let sig = baltrit64_text_signature("audit ecstatica tspline hyperfocal shaders");
        let hit = lookup_verified_rlvr_ops(&dir, "audit ecstatica tspline hyperfocal shaders", sig);
        assert!(hit.is_some());
        assert_eq!(sample_rlvr_training_samples(&dir, 0, 4).len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn baltrit_student_router_gpu_and_cpu_exact_parity() {
        let mut readout = [[0.0_f32; 64]; 16];
        for (c, row) in readout.iter_mut().enumerate() {
            row[(c * 4) % 64] = 1.8;
            row[(c * 4 + 1) % 64] = -1.2;
        }
        let student = BalTritStudentRouter::distill_from_readout(&readout);
        let mut feat = [0.0_f32; 64];
        feat[12] = 0.9;
        feat[13] = -0.6;
        let (cls_cpu, conf_cpu, gpu_c) = student.predict_fast(&feat, false);
        assert!(!gpu_c);
        assert_eq!(cls_cpu, 3);
        let (cls_gpu, conf_gpu, _) = student.predict_fast(&feat, true);
        assert_eq!(cls_cpu, cls_gpu);
        assert!((conf_cpu - conf_gpu).abs() < 1e-5);
    }
}

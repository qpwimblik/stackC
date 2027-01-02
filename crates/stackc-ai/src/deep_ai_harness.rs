//! Secondary Self-Evolution AI Harness & Prompt-Only `deep_calc` Connection Bridge.
//!
//! Pure Rust `std` (`fan_out = 5`, `cycles = 0`, zero unchecked unwrap):
//! - Background daemon never connects through user-facing AI prompt endpoints unless
//!   a user/agent prompt explicitly invokes `connect_prompt_through_deep_calc` (`prompt_only_connect = true`).
//! - Secondary harness continuously mutates & verifies a 6-gene meta-policy steering
//!   shadow training + Fisher partial-merge acceptance + corpus curation ratio across the
//!   4+4 x 256 MiB O(1) LMs with durable `.bak` state in `target/deep_lm_vault/checkpoints/ai_harness.state`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use stackc::altbt_swar::BalTrit64;
#[cfg(test)]
use stackc::altbt_swar::gray_enc;
use stackc::deep_entropy_stream::DeepEntropyStream;
use crate::deep_evolve_opt::{load_or_init_evolve_opt, save_evolve_opt};
use stackc_lm::deep_ai_router::{
    ask_sc_top_runs_ai, code_intuition_classify, format_neural_notes_block,
    plan_sc_top_runs_batch, run_sc_top_runs_ai_workflow,
};
pub use stackc_lm::deep_inkling_takeover;
pub use crate::deep_neuro_foundry;
use stackc::deep_io::{now_secs, read_text_with_backup, sanitize_field, write_durable_with_backup};
use stackc_lm::deep_lm4_256m::{
    format_lm4_compact, infer_all_4_mains_o1, run_lm4_train_and_merge_step, save_lm4_checkpoint,
    PartialMergeOutcome,
};
use stackc_lm::deep_lm_corpus::{curate_training_corpus, sample_training_batch, TrainingSample};
#[cfg(test)]
use stackc::deep_neuro_math::guan_gray_trit_step;
use stackc::ecstatica_engine::ParallelPool;
#[cfg(test)]
use stackc::hyperfocal::hf_asinh_fast_f32;

#[derive(Clone, Debug)]
pub struct SecondaryHarnessState {
    pub version: usize,
    pub updated_ts: u64,
    pub harness_gen: usize,
    pub mutations_tried: usize,
    pub promotions: usize,
    pub best_fitness: f64,
    pub prompt_calls_served: usize,
    pub prompt_only_connect: bool,
    pub genome: [f64; 6], // [merge_alpha_bias, merge_sparsity_frac, rwkv_distill_budget, qwen_curate_ratio, prompt_enhance_weight, sc_mgmt_prune_thresh]
    pub dir_trit: BalTrit64,
    pub used_backup: bool,
    pub no_promo_streak: usize,
    pub best_hv3d: f64,
    pub ipop_restarts: usize,
    pub last_seed_hex: String,
}

#[derive(Clone, Debug, Default)]
pub struct HarnessCycleReport {
    pub harness_gen: usize,
    pub promoted: bool,
    pub fitness: f64,
    pub merges_accepted_step: usize,
    pub merges_rejected_step: usize,
    pub corpus_compact: String,
    pub lm4_compact: String,
    pub ckpt_bytes: u64,
    pub elapsed_ms: f64,
    pub compact_line: String,
    pub hv3d: f64,
    pub hv3d_delta: f64,
    pub ipop_restarted: bool,
    pub seed_hex: String,
    pub receipt_sha256: String,
}

#[derive(Clone, Debug)]
pub struct PromptBridgeResult {
    pub prompt: String,
    pub tier_label: String,
    pub cached: bool,
    pub o1_infer_total_us: f64,
    pub lm4_priors: String,
    pub ops: Vec<String>,
    pub batch_summary: String,
    pub diagnosis_or_answer: String,
    pub total_ms: f64,
    pub prompt_calls_served: usize,
}

pub fn harness_state_path(ws: &Path) -> PathBuf {
    ws.join("target")
        .join("deep_lm_vault")
        .join("checkpoints")
        .join("ai_harness.state")
}

pub fn default_harness_state() -> SecondaryHarnessState {
    SecondaryHarnessState {
        version: 1,
        updated_ts: now_secs(),
        harness_gen: 1,
        mutations_tried: 0,
        promotions: 0,
        best_fitness: 0.0,
        prompt_calls_served: 0,
        prompt_only_connect: true,
        genome: [0.42, 0.55, 0.72, 0.65, 0.85, 0.70],
        dir_trit: BalTrit64::ZERO,
        used_backup: false,
        no_promo_streak: 0,
        best_hv3d: 0.0,
        ipop_restarts: 0,
        last_seed_hex: String::new(),
    }
}

pub fn load_or_seed_harness_state(ws: &Path) -> SecondaryHarnessState {
    let p = harness_state_path(ws);
    let Some((txt, used_backup)) = read_text_with_backup(&p, "DCAIH1|") else {
        return default_harness_state();
    };
    let mut st = default_harness_state();
    st.used_backup = used_backup;
    for line in txt.lines() {
        let Some(rest) = line.trim().strip_prefix("DCAIH1|") else {
            continue;
        };
        for kv in rest.split('|') {
            let Some((k, v)) = kv.split_once('=') else {
                continue;
            };
            match k {
                "ver" => st.version = v.parse().unwrap_or(1),
                "upd_ts" => st.updated_ts = v.parse().unwrap_or(0),
                "gen" => st.harness_gen = v.parse().unwrap_or(1).max(1),
                "mut" => st.mutations_tried = v.parse().unwrap_or(0),
                "prom" => st.promotions = v.parse().unwrap_or(0),
                "fit" => st.best_fitness = v.parse().unwrap_or(0.0),
                "pcalls" => st.prompt_calls_served = v.parse().unwrap_or(0),
                "ponly" => st.prompt_only_connect = v != "0" && !v.eq_ignore_ascii_case("false"),
                "genome" => {
                    for (idx, part) in v.split(',').take(6).enumerate() {
                        if let Ok(val) = part.trim().parse::<f64>() {
                            if val.is_finite() {
                                st.genome[idx] = val;
                            }
                        }
                    }
                }
                "dtrit" => {
                    if let Some((ps, ns)) = v.split_once(':') {
                        let tp = u64::from_str_radix(ps.trim(), 16).unwrap_or(0);
                        let tn = u64::from_str_radix(ns.trim(), 16).unwrap_or(0);
                        st.dir_trit = BalTrit64::new(tp, tn);
                    }
                }
                "streak" => st.no_promo_streak = v.parse().unwrap_or(0),
                "hv3d" => st.best_hv3d = v.parse::<f64>().unwrap_or(0.0).clamp(0.0, 1.0),
                "ipop" => st.ipop_restarts = v.parse().unwrap_or(0),
                "seed" => st.last_seed_hex = v.trim().to_string(),
                _ => {}
            }
        }
    }
    st
}

pub fn save_harness_state(ws: &Path, st: &mut SecondaryHarnessState) -> Result<(), String> {
    st.updated_ts = now_secs();
    let payload = format!(
        "DCAIH1|ver={}|upd_ts={}|gen={}|mut={}|prom={}|fit={:.4}|pcalls={}|ponly={}|genome={:.4},{:.4},{:.4},{:.4},{:.4},{:.4}|dtrit={:x}:{:x}|streak={}|hv3d={:.4}|ipop={}|seed={}\n",
        st.version,
        st.updated_ts,
        st.harness_gen,
        st.mutations_tried,
        st.promotions,
        st.best_fitness,
        st.prompt_calls_served,
        st.prompt_only_connect,
        st.genome[0],
        st.genome[1],
        st.genome[2],
        st.genome[3],
        st.genome[4],
        st.genome[5],
        st.dir_trit.pos,
        st.dir_trit.neg,
        st.no_promo_streak,
        st.best_hv3d,
        st.ipop_restarts,
        sanitize_field(&st.last_seed_hex),
    );
    write_durable_with_backup(&harness_state_path(ws), payload.as_bytes())
}

#[cfg(test)]
fn mutate_harness_genome(
    seed: &[f64; 6],
    step: usize,
    stagnation: usize,
    dir_trit: BalTrit64,
) -> [f64; 6] {
    const BOUNDS: [(f64, f64); 6] = [
        (0.15, 0.85),
        (0.20, 0.95),
        (0.40, 1.00),
        (0.30, 0.95),
        (0.50, 1.00),
        (0.40, 0.95),
    ];
    let phi = 0.618_033_988_75_f64;
    let mask = (gray_enc(1, (step + 1) as i64) & 0x3F) as usize;
    let focus = if stagnation >= 8 {
        0.55_f32
    } else if stagnation >= 4 {
        0.85_f32
    } else {
        2.40_f32
    };
    let inv_f = 1.0 / hf_asinh_fast_f32(focus).max(1e-5);
    let mut g = *seed;
    for i in 0..6 {
        let phase = (((step + 1) * (i * 2 + 5)) as f64) * phi;
        let frac = phase - phase.floor();
        let (lo, hi) = BOUNDS[i];
        let u = (frac * 2.0 - 1.0) as f32;
        let warped = (hf_asinh_fast_f32(u * focus) * inv_f) as f64;
        let gray_bit = ((mask >> i) & 1) != 0;
        let mask_scale = if mask == 0 || gray_bit { 1.0 } else { 0.30 };
        let amp = if stagnation >= 8 {
            0.22
        } else if stagnation >= 4 {
            0.16
        } else {
            0.12
        };
        let raw_step = warped * (hi - lo) * amp * mask_scale;
        let mut hint = dir_trit.get(i);
        if hint == 0 {
            hint = guan_gray_trit_step(step, i);
        } else if stagnation >= 8 && gray_bit {
            hint = -hint;
        }
        let directed = if hint > 0 {
            raw_step.abs() * 0.65
        } else if hint < 0 {
            -raw_step.abs() * 0.65
        } else {
            raw_step
        };
        g[i] = (g[i] + directed).clamp(lo, hi);
    }
    g
}

fn update_dir_trit_momentum(prev_trit: BalTrit64, prev_g: &[f64; 6], cand_g: &[f64; 6], promoted: bool) -> BalTrit64 {
    let mut pos = 0u64;
    let mut neg = 0u64;
    for i in 0..6 {
        let diff = cand_g[i] - prev_g[i];
        if diff.abs() < 1e-4 {
            let old = prev_trit.get(i);
            if old > 0 {
                pos |= 1u64 << i;
            } else if old < 0 {
                neg |= 1u64 << i;
            }
            continue;
        }
        let good_sign = if promoted { diff > 0.0 } else { diff < 0.0 };
        if good_sign {
            pos |= 1u64 << i;
        } else {
            neg |= 1u64 << i;
        }
    }
    BalTrit64::new(pos, neg)
}

fn score_harness_cycle(outcomes: &[PartialMergeOutcome], infer_us: f64, val_loss: f32) -> f64 {
    let acc_cnt = outcomes.iter().filter(|o| o.accepted).count() as f64;
    let accept_ratio = acc_cnt / (outcomes.len().max(1) as f64);
    let val_gain: f64 = outcomes
        .iter()
        .map(|o| ((o.val_before - o.val_after) as f64).max(-0.05))
        .sum::<f64>();
    let anc_pen: f64 = outcomes
        .iter()
        .map(|o| ((o.anchor_after - o.anchor_before) as f64).max(0.0))
        .sum::<f64>();
    let lat_bonus = (250.0 / infer_us.max(8.0)).clamp(0.2, 1.0);
    let loss_term = (3.0 - (val_loss as f64)).clamp(0.0, 2.5);
    (40.0 * loss_term + 28.0 * accept_ratio + 16.0 * lat_bonus + 16.0 * (val_gain * 5.0).clamp(0.0, 1.0) - anc_pen * 30.0)
        .clamp(0.0, 100.0)
}

pub fn format_harness_compact(st: &SecondaryHarnessState) -> String {
    format!(
        "gen={}|prom={}/{}|fit={:.2}|alpha={:.2}|sparsity={:.2}|hv3d={:.3}|ipop={}|streak={}|pcalls={}|prompt_only={}",
        st.harness_gen,
        st.promotions,
        st.mutations_tried,
        st.best_fitness,
        st.genome[0],
        st.genome[1],
        st.best_hv3d,
        st.ipop_restarts,
        st.no_promo_streak,
        st.prompt_calls_served,
        st.prompt_only_connect
    )
}

/// Runs 1 secondary self-evolution harness cycle: optional corpus curation (offline/online),
/// continuous training across the 4 Shadow `256 MiB` LMs, verified Fisher partial merging into
/// the 4 Main `256 MiB` LMs, fitness gating, and power-loss durable checkpoint commit.
pub fn run_secondary_harness_step(
    ws: &Path,
    allow_internet: bool,
    allow_ai: bool,
    pool: &ParallelPool,
) -> Result<HarnessCycleReport, String> {
    let t0 = Instant::now();
    let mut h_st = load_or_seed_harness_state(ws);
    let mut opt_st = load_or_init_evolve_opt(ws);
    opt_st.harness.no_promo_streak = h_st.no_promo_streak;
    let mut stream = DeepEntropyStream::from_hw_lhl("ai_harness");
    let (cand, bin, ipop_restarted) = opt_st.harness.propose_harness_genome(&h_st.genome, &mut stream);
    let cand_genome = cand.genome;
    h_st.mutations_tried += 1;

    let mut alpha_bias = cand_genome[0] as f32;
    let mut sparsity_bias = cand_genome[1] as f32;
    let corp_compact = if allow_internet || allow_ai {
        match curate_training_corpus(ws, allow_internet, allow_ai, None, 2) {
            Ok(cr) => {
                if let Some(a) = cr.suggested_alpha {
                    alpha_bias = (alpha_bias * 0.65 + a * 0.35).clamp(0.12, 0.85);
                }
                if let Some(s) = cr.suggested_sparsity {
                    sparsity_bias = (sparsity_bias * 0.65 + s * 0.35).clamp(0.20, 0.95);
                }
                cr.compact_line
            }
            Err(e) => format!("curate_err={}", e),
        }
    } else {
        let batch_n = sample_training_batch(ws, "harness_evo", 1, h_st.harness_gen).len();
        format!("offline_ready(samples={})", batch_n)
    };

    let (lm_st, outcomes) = run_lm4_train_and_merge_step(ws, pool, alpha_bias, sparsity_bias, 4)?;
    let acc_n = outcomes.iter().filter(|o| o.accepted).count();
    let rej_n = outcomes.len().saturating_sub(acc_n);
    let fitness = score_harness_cycle(&outcomes, lm_st.last_infer_us, lm_st.mean_val_loss);
    let loss_norm = ((3.0 - (lm_st.mean_val_loss as f64)) / 2.5).clamp(0.0, 1.0);
    let accept_ratio = (acc_n as f64) / (outcomes.len().max(1) as f64);
    let anc_pen: f64 = outcomes
        .iter()
        .map(|o| ((o.anchor_after - o.anchor_before) as f64).max(0.0))
        .sum();
    let lat_norm = (250.0 / lm_st.last_infer_us.max(8.0)).clamp(0.2, 1.0);
    let anchor_lat_robust = (lat_norm - anc_pen * 2.0).clamp(0.0, 1.0);
    let rcpt = stream.receipt();
    let fb = opt_st.harness.record_harness_outcome(
        &cand,
        bin,
        acc_n,
        rej_n,
        fitness,
        [loss_norm, accept_ratio, anchor_lat_robust],
        &rcpt,
    );

    let mut promoted = false;
    let is_promo = h_st.best_fitness == 0.0 || fb.promoted || fitness >= h_st.best_fitness;
    h_st.dir_trit = update_dir_trit_momentum(h_st.dir_trit, &h_st.genome, &cand_genome, is_promo);
    if is_promo {
        h_st.best_fitness = h_st.best_fitness.max(fitness);
        h_st.genome = cand_genome;
        h_st.promotions += 1;
        h_st.harness_gen += 1;
        h_st.no_promo_streak = 0;
        opt_st.harness.no_promo_streak = 0;
        promoted = true;
    } else {
        h_st.no_promo_streak = opt_st.harness.no_promo_streak;
    }
    h_st.best_hv3d = fb.hv3d;
    h_st.ipop_restarts = opt_st.harness.ipop_restarts;
    h_st.last_seed_hex = rcpt.seed_hex.clone();
    save_evolve_opt(ws, &mut opt_st)?;
    save_harness_state(ws, &mut h_st)?;

    let h_compact = format_harness_compact(&h_st);
    let ckpt_bytes = save_lm4_checkpoint(ws, &lm_st, &h_compact)?;
    let lm4_compact = format_lm4_compact(&lm_st);
    let tk_st = deep_inkling_takeover::maybe_run_daemon_coding_step(ws, allow_ai, h_st.harness_gen);
    if h_st.harness_gen % 2 == 0 {
        let _ = deep_neuro_foundry::nf_daemon_micro_step(ws, allow_ai, h_st.harness_gen);
    }
    let tk_compact = deep_inkling_takeover::format_takeover_compact(&tk_st);
    let compact_line = format!(
        "{}|harness({})|{}|takeover={}",
        lm4_compact, h_compact, corp_compact, tk_compact
    );

    Ok(HarnessCycleReport {
        harness_gen: h_st.harness_gen,
        promoted,
        fitness,
        merges_accepted_step: acc_n,
        merges_rejected_step: rej_n,
        corpus_compact: corp_compact,
        lm4_compact,
        ckpt_bytes,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        compact_line,
        hv3d: fb.hv3d,
        hv3d_delta: fb.hv3d_delta,
        ipop_restarted,
        seed_hex: rcpt.seed_hex,
        receipt_sha256: rcpt.receipt_sha256,
    })
}

/// Prompt-Only Connection Bridge: connects through to `sc_top_runs_deep_calc` AI & solver
/// infrastructure ONLY when the user/agent explicitly calls up a prompt, enhancing it in O(1)
/// time via the 4 Main `256 MiB` LMs before delegating to CUDA Qwen+RWKV / deterministic batching.
pub fn connect_prompt_through_deep_calc(
    ws: &Path,
    prompt: &str,
    execute_batch: bool,
) -> PromptBridgeResult {
    let t0 = Instant::now();
    let clean = prompt.trim();
    let eff = if clean.is_empty() {
        "audit ecstatica hyperfocal conic culling and sc_top_runs management"
    } else {
        clean
    };

    let (outs, mut lm_st) = infer_all_4_mains_o1(ws, eff);
    let o1_us: f64 = outs.iter().map(|o| o.latency_us).sum();
    let intui = code_intuition_classify(eff);
    let priors = format!(
        "qwen={}({:.2},op={}); rwkv={}({:.2},op={}); mgmt={}({:.2},op={}); harn={}({:.2},op={}); trit64={}({:.2},op={})",
        outs[0].best_class,
        outs[0].confidence,
        outs[0].recommended_sc_op,
        outs[1].best_class,
        outs[1].confidence,
        outs[1].recommended_sc_op,
        outs[2].best_class,
        outs[2].confidence,
        outs[2].recommended_sc_op,
        outs[3].best_class,
        outs[3].confidence,
        outs[3].recommended_sc_op,
        intui.domain,
        intui.confidence,
        intui.recommended_op,
    );
    let note_hint = format_neural_notes_block(ws, eff, None, 1, 120, false);
    let augmented = if note_hint.is_empty() {
        format!(
            "{} [LM4-O1: {}; {}; {}; Trit64: {}]",
            eff,
            outs[0].recommended_sc_op,
            outs[1].recommended_sc_op,
            outs[2].recommended_sc_op,
            intui.recommended_op
        )
    } else {
        format!(
            "{} [LM4-O1: {}; {}; {}; Trit64: {} | {}]",
            eff,
            outs[0].recommended_sc_op,
            outs[1].recommended_sc_op,
            outs[2].recommended_sc_op,
            intui.recommended_op,
            note_hint.replace('\n', " ")
        )
    };

    let (tier_label, cached, ops, batch_summary, diag_or_ans) = if execute_batch {
        let wf = run_sc_top_runs_ai_workflow(ws, &augmented);
        (
            wf.plan.tier_label,
            wf.plan.cached,
            wf.plan.ops,
            wf.batch_res.compact_summary,
            wf.diagnosis,
        )
    } else if eff.ends_with('?') || eff.to_ascii_lowercase().starts_with("ask ") {
        let ans = ask_sc_top_runs_ai(ws, &augmented);
        (
            ans.tier_label,
            ans.cached,
            vec![outs[0].recommended_sc_op.to_string(), outs[2].recommended_sc_op.to_string()],
            "prompt_ask".to_string(),
            ans.answer,
        )
    } else {
        let plan = plan_sc_top_runs_batch(ws, &augmented);
        (
            plan.tier_label,
            plan.cached,
            plan.ops,
            "prompt_plan".to_string(),
            plan.rationale,
        )
    };

    // Feed live prompt signal back into Shadow LM trainer locally & persist
    let prompt_smp = TrainingSample {
        text: format!("{} {}", eff, priors),
        domain_id: 2,
        quality: 0.94,
        target_class: outs[2].best_class,
    };
    let _ = lm_st.trains[2].train_step_o1(&prompt_smp, 0.06);
    lm_st.train_steps += 1;

    let mut h_st = load_or_seed_harness_state(ws);
    h_st.prompt_calls_served += 1;
    let _ = save_harness_state(ws, &mut h_st);
    let _ = save_lm4_checkpoint(ws, &lm_st, &format_harness_compact(&h_st));

    PromptBridgeResult {
        prompt: sanitize_field(eff),
        tier_label,
        cached,
        o1_infer_total_us: o1_us,
        lm4_priors: priors,
        ops,
        batch_summary,
        diagnosis_or_answer: sanitize_field(&diag_or_ans),
        total_ms: t0.elapsed().as_secs_f64() * 1000.0,
        prompt_calls_served: h_st.prompt_calls_served,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{
        load_or_seed_harness_state, run_secondary_harness_step,
    };
    use stackc::ecstatica_engine::ParallelPool;

    #[test]
    fn secondary_harness_evolves_and_persists_durably() {
        let dir = std::env::temp_dir().join(format!("stackc_harness_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let pool = ParallelPool::new(Some(2));
        let r1 = run_secondary_harness_step(&dir, false, false, &pool);
        assert!(r1.is_ok());
        let r2 = run_secondary_harness_step(&dir, false, false, &pool);
        assert!(r2.is_ok());
        let h = load_or_seed_harness_state(&dir);
        assert!(h.prompt_only_connect);
        assert!(h.mutations_tried >= 2);
        assert!(h.best_fitness > 0.0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn harness_hf_foveal_gray_mutation_adapts_focus_and_respects_bounds() {
        const BOUNDS: [(f64, f64); 6] = [
            (0.15, 0.85),
            (0.20, 0.95),
            (0.40, 1.00),
            (0.30, 0.95),
            (0.50, 1.00),
            (0.40, 0.95),
        ];
        let seed = [0.42, 0.55, 0.72, 0.65, 0.85, 0.70];
        let exploit = super::mutate_harness_genome(&seed, 3, 0, stackc::altbt_swar::BalTrit64::ZERO);
        let explore = super::mutate_harness_genome(&seed, 3, 6, stackc::altbt_swar::BalTrit64::ZERO);
        let plateau = super::mutate_harness_genome(&seed, 3, 10, stackc::altbt_swar::BalTrit64::new(0x3F, 0));
        for i in 0..6 {
            assert!(exploit[i] >= BOUNDS[i].0 && exploit[i] <= BOUNDS[i].1);
            assert!(explore[i] >= BOUNDS[i].0 && explore[i] <= BOUNDS[i].1);
            assert!(plateau[i] >= BOUNDS[i].0 && plateau[i] <= BOUNDS[i].1);
        }
        let d_exploit: f64 = seed.iter().zip(exploit.iter()).map(|(a, b)| (a - b).abs()).sum();
        let d_explore: f64 = seed.iter().zip(explore.iter()).map(|(a, b)| (a - b).abs()).sum();
        let d_plateau: f64 = explore.iter().zip(plateau.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(d_explore > d_exploit, "expected stagnated explore {} > exploit {}", d_explore, d_exploit);
        assert!(d_plateau > 1e-4, "expected stagnation=10 plateau escape step, got {}", d_plateau);
    }

    #[test]
    fn phase1_harness_tracks_consecutive_streak_hv3d_and_lhl_receipt() {
        let dir = std::env::temp_dir().join(format!("stackc_harness_p1_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let pool = ParallelPool::new(Some(2));
        let r1 = run_secondary_harness_step(&dir, false, false, &pool).expect("step 1");
        let r2 = run_secondary_harness_step(&dir, false, false, &pool).expect("step 2");
        assert_eq!(r1.seed_hex.len(), 64);
        assert_eq!(r2.seed_hex.len(), 64);
        assert_eq!(r2.receipt_sha256.len(), 64);
        assert!(r2.hv3d > 0.0, "expected hv3d > 0, got {}", r2.hv3d);
        assert!(crate::deep_evolve_opt::evolve_opt_state_path(&dir).is_file());
        let h = load_or_seed_harness_state(&dir);
        assert!(h.best_hv3d > 0.0);
        assert_eq!(h.last_seed_hex, r2.seed_hex);
        let _ = fs::remove_dir_all(&dir);
    }
}

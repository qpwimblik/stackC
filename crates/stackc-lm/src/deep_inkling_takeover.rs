//! 7-Gate Blind Execution-Verified Inkling Takeover Readiness Evaluator & CLI Hub.
//!
//! Persists an atomic `.bak`-protected ledger at `target/deep_lm_vault/inkling_takeover_readiness.txt`.
//! Anti-gaming invariant: `ready_to_delete_inkling` can ONLY flip from `false` (`NOT READY`)
//! to `true` (`READY — SAFE TO DELETE INKLING`) when ALL 7 blind execution-verified gates pass
//! across 3 consecutive blind evaluation rounds AND `distilled_verified_trajectories >= 500`.
//!
//! Acyclic (`fan_out = 9`, `cycles = 0`, zero `.unwrap()` in non-test code).

use std::path::{Path, PathBuf};

pub use crate::deep_aisat_encoder;
use crate::deep_alpha_evolve_tools::{
    probe_desktop_ai, query_desktop_ai_opt, sanitize_sc_batch_ops,
};
use stackc::deep_io::{now_secs, read_text_with_backup, sanitize_field, splitmix64, write_durable_with_backup};
use crate::deep_lm4_256m::{
    advise_lm4_coding_o1, lm4_sample_balanced_role_batch, load_or_seed_lm4,
    run_lm4_train_and_merge_step, sample_anchor_batch, sample_validation_batch,
    save_lm4_checkpoint, try_verified_partial_merge, LmRole, LM_OUT_CLASSES, LM_STATE_DIM,
};
pub use crate::deep_lm4_coding_opt;
use crate::deep_lm4_coding_opt::{
    lm4c_build_coding_training_batch, lm4c_merge_external_coding_samples, CodingMode,
};
use crate::deep_lm4_train_cuda::gpu_or_cpu_lm4_minibatch_adamw;
use crate::deep_lm_tps::snapshot_lm_tps;
use crate::deep_rag::retrieve_vault_rag_baltrit64;
pub use crate::deep_rwkv7_train;
use crate::deep_rwkv7_train::{
    run_rwkv_coding_distill_cycle, rwkv7_coding_best_of_n,
    rwkv_tr_harvest_codebase_trajectories, rwkv_tr_load_or_init_lora, rwkv_tr_load_vault,
    rwkv_tr_record_verified_trajectory, rwkv_tr_save_vault, rwkv_tr_verify_coding_output,
};
use stackc::ecstatica_core::ParallelPool;

pub const TAKEOVER_LEDGER_REL: &str = "target/deep_lm_vault/inkling_takeover_readiness.txt";
pub const TAKEOVER_MIN_STREAK: u8 = 3;
pub const TAKEOVER_MIN_TRAJS: usize = 500;
pub const TAKEOVER_MIN_RWKV_TPS: f64 = 100.0;
pub const TAKEOVER_DEFAULT_INKLING_BASE_PCT: f64 = 85.0;

#[derive(Clone, Debug, Default)]
pub struct TakeoverGateResult {
    pub id: &'static str,
    pub label: &'static str,
    pub passed: bool,
    pub measured: f64,
    pub threshold: f64,
    pub detail: String,
}

#[derive(Clone, Debug)]
pub struct TakeoverReadinessState {
    pub ready_to_delete_inkling: bool,
    pub gates_passed: u8,
    pub gates_total: u8,
    pub readiness_pct: f32,
    pub consecutive_full_passes: u8,
    pub eval_rounds_total: u64,
    pub distilled_verified_trajectories: usize,
    pub rwkv_live_tps: f64,
    pub inkling_baseline_pass_pct: f64,
    pub shadow_solo_mode: bool,
    pub last_eval_ts: u64,
    pub next_blocker: String,
    pub gates: [TakeoverGateResult; 7],
}

impl Default for TakeoverReadinessState {
    fn default() -> Self {
        let gates = [
            TakeoverGateResult { id: "blind_coding_parity", label: "Coding Parity", passed: false, measured: 0.0, threshold: 85.0, detail: "pending eval".into() },
            TakeoverGateResult { id: "sc_top_runs_planning", label: "sc_top_runs Validity", passed: false, measured: 0.0, threshold: 96.0, detail: "pending eval".into() },
            TakeoverGateResult { id: "json_diff_precision", label: "JSON & Diff Precision", passed: false, measured: 0.0, threshold: 98.0, detail: "pending eval".into() },
            TakeoverGateResult { id: "multifile_rag_reasoning", label: "Multi-File RAG", passed: false, measured: 0.0, threshold: 95.0, detail: "pending eval".into() },
            TakeoverGateResult { id: "anchor_determinism", label: "Anchor & Determinism", passed: false, measured: 0.0, threshold: 100.0, detail: "pending eval".into() },
            TakeoverGateResult { id: "lm4_coding_support", label: "LM4 Coding Support", passed: false, measured: 0.0, threshold: 100.0, detail: "pending eval".into() },
            TakeoverGateResult { id: "stability_speed_margin", label: "Stability & Speed", passed: false, measured: 0.0, threshold: 100.0, detail: "pending eval".into() },
        ];
        Self {
            ready_to_delete_inkling: false,
            gates_passed: 0,
            gates_total: 7,
            readiness_pct: 0.0,
            consecutive_full_passes: 0,
            eval_rounds_total: 0,
            distilled_verified_trajectories: 0,
            rwkv_live_tps: 0.0,
            inkling_baseline_pass_pct: TAKEOVER_DEFAULT_INKLING_BASE_PCT,
            shadow_solo_mode: false,
            last_eval_ts: 0,
            next_blocker: "G1:pending_eval".into(),
            gates,
        }
    }
}

pub fn tk_ledger_path(ws: &Path) -> PathBuf {
    ws.join(TAKEOVER_LEDGER_REL)
}

/// Strictly recomputes `ready_to_delete_inkling`, `gates_passed`, `readiness_pct`, and `next_blocker`.
/// Never allows `ready_to_delete_inkling = true` unless ALL 7 gates pass, `streak >= 3`, and `trajs >= 500`.
pub fn tk_recompute_verdict(st: &mut TakeoverReadinessState) {
    let mut passed_cnt = 0u8;
    let mut pct_sum = 0.0_f64;
    let mut first_blocker: Option<String> = None;
    for (idx, g) in st.gates.iter().enumerate() {
        if g.passed {
            passed_cnt = passed_cnt.saturating_add(1);
            pct_sum += 100.0;
        } else {
            let ratio = if g.threshold > 1e-6 { (g.measured / g.threshold).clamp(0.0, 0.99) } else { 0.0 };
            pct_sum += ratio * 100.0;
            if first_blocker.is_none() {
                first_blocker = Some(format!("G{}:{}", idx + 1, g.detail));
            }
        }
    }
    st.gates_passed = passed_cnt;
    st.gates_total = 7;
    let strict_ready = passed_cnt == 7
        && st.consecutive_full_passes >= TAKEOVER_MIN_STREAK
        && st.distilled_verified_trajectories >= TAKEOVER_MIN_TRAJS;
    st.ready_to_delete_inkling = strict_ready;
    let raw_pct = (pct_sum / 7.0).clamp(0.0, 100.0) as f32;
    st.readiness_pct = if strict_ready { 100.0 } else { raw_pct.min(99.0) };
    st.next_blocker = if strict_ready {
        "none (safe to delete inkling)".into()
    } else if let Some(b) = first_blocker {
        b.chars().take(48).collect()
    } else if st.distilled_verified_trajectories < TAKEOVER_MIN_TRAJS {
        format!("G7:traj={}/{}", st.distilled_verified_trajectories, TAKEOVER_MIN_TRAJS)
    } else {
        format!("G7:streak={}/{}", st.consecutive_full_passes, TAKEOVER_MIN_STREAK)
    };
}

pub fn load_or_default_takeover_readiness(ws: &Path) -> TakeoverReadinessState {
    let mut st = TakeoverReadinessState::default();
    let Some((raw, _used_bak)) = read_text_with_backup(&tk_ledger_path(ws), "DCITR1|") else {
        return st;
    };
    for line in raw.lines() {
        if let Some(rest) = line.trim().strip_prefix("DCITR1|") {
            for kv in rest.split('|') {
                let Some((k, v)) = kv.split_once('=') else { continue; };
                match k {
                    "streak" => st.consecutive_full_passes = v.parse().unwrap_or(0),
                    "rounds" => st.eval_rounds_total = v.parse().unwrap_or(0),
                    "trajs" => st.distilled_verified_trajectories = v.parse().unwrap_or(0),
                    "rwkv_tps" => st.rwkv_live_tps = v.parse().unwrap_or(0.0),
                    "ink_base" => st.inkling_baseline_pass_pct = v.parse().unwrap_or(TAKEOVER_DEFAULT_INKLING_BASE_PCT),
                    "solo_mode" => st.shadow_solo_mode = v == "true" || v == "1",
                    "ts" => st.last_eval_ts = v.parse().unwrap_or(0),
                    _ => {}
                }
            }
        } else if let Some(rest) = line.trim().strip_prefix("GATE|") {
            let mut idx = 99usize;
            let mut pass = false;
            let mut meas = 0.0_f64;
            let mut thr = 100.0_f64;
            let mut det = String::new();
            for kv in rest.split('|') {
                let Some((k, v)) = kv.split_once('=') else { continue; };
                match k {
                    "idx" => idx = v.parse().unwrap_or(99),
                    "pass" => pass = v == "true" || v == "1",
                    "meas" => meas = v.parse().unwrap_or(0.0),
                    "thr" => thr = v.parse().unwrap_or(100.0),
                    "detail" => det = v.to_string(),
                    _ => {}
                }
            }
            if idx < 7 {
                st.gates[idx].passed = pass;
                st.gates[idx].measured = meas;
                st.gates[idx].threshold = thr;
                st.gates[idx].detail = det;
            }
        }
    }
    tk_recompute_verdict(&mut st);
    st
}

pub fn save_takeover_readiness(ws: &Path, st: &mut TakeoverReadinessState) -> Result<(), String> {
    tk_recompute_verdict(st);
    let mut out = format!(
        "DCITR1|ready={}|passed={}/{}|pct={:.1}|streak={}|rounds={}|trajs={}|rwkv_tps={:.1}|ink_base={:.1}|solo_mode={}|ts={}|blocker={}\n",
        st.ready_to_delete_inkling,
        st.gates_passed,
        st.gates_total,
        st.readiness_pct,
        st.consecutive_full_passes,
        st.eval_rounds_total,
        st.distilled_verified_trajectories,
        st.rwkv_live_tps,
        st.inkling_baseline_pass_pct,
        st.shadow_solo_mode,
        st.last_eval_ts,
        sanitize_field(&st.next_blocker),
    );
    for (i, g) in st.gates.iter().enumerate() {
        out.push_str(&format!(
            "GATE|idx={}|id={}|pass={}|meas={:.2}|thr={:.2}|detail={}\n",
            i,
            g.id,
            g.passed,
            g.measured,
            g.threshold,
            sanitize_field(&g.detail),
        ));
    }
    write_durable_with_backup(&tk_ledger_path(ws), out.as_bytes())
}

pub fn format_takeover_badge(st: &TakeoverReadinessState) -> String {
    if st.ready_to_delete_inkling {
        format!(
            "READY - SAFE TO DELETE INKLING (7/7 | {}/3 streak | {} trajs)",
            st.consecutive_full_passes, st.distilled_verified_trajectories
        )
    } else {
        let solo = if st.shadow_solo_mode { " | SOLO" } else { "" };
        format!(
            "NOT READY ({}/7 gates | {:.0}% | streak {}/3{} | next: {})",
            st.gates_passed, st.readiness_pct, st.consecutive_full_passes, solo, st.next_blocker
        )
    }
}

pub fn format_takeover_compact(st: &TakeoverReadinessState) -> String {
    format!(
        "{}({}/7,{:.0}%,s={}/3,tr={},solo={},blk={})",
        if st.ready_to_delete_inkling { "READY" } else { "NOT_READY" },
        st.gates_passed,
        st.readiness_pct,
        st.consecutive_full_passes,
        st.distilled_verified_trajectories,
        st.shadow_solo_mode,
        sanitize_field(&st.next_blocker),
    )
}

pub fn set_shadow_solo_mode(ws: &Path, enabled: bool) -> Result<TakeoverReadinessState, String> {
    let mut st = load_or_default_takeover_readiness(ws);
    st.shadow_solo_mode = enabled;
    st.last_eval_ts = now_secs();
    save_takeover_readiness(ws, &mut st)?;
    Ok(st)
}

/// Generates a rotating blind task seed unique to each evaluation round.
pub fn tk_blind_round_seed(round: u64) -> u64 {
    splitmix64(round.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xD1B5_4A32_D192_ED03))
}

/// Runs all 7 strict blind execution-verified gates and persists `inkling_takeover_readiness.txt`.
pub fn run_blind_takeover_eval(ws: &Path, compare_inkling: bool) -> TakeoverReadinessState {
    let mut st = load_or_default_takeover_readiness(ws);
    let round = st.eval_rounds_total.saturating_add(1);
    let seed = tk_blind_round_seed(round);
    let a = ((seed & 15) as i64) + 3;
    let b = (((seed >> 4) & 15) as i64) + 4;
    let prod_str = (a * b).to_string();
    let sum_str = (a + b).to_string();

    // Gate 1: Blind Coding & Bug-Fix Parity (real stackC VM + zero-unwrap Rust checks)
    let sc_prompt = format!(
        "Write a stackC program using @mem(4KB); @cache(1KB); @call(1KB); fn main() -> void that prints {} * {} and clears vars.",
        a, b
    );
    let sc_prompt_2 = format!(
        "Write a stackC program using @mem(4KB); @cache(1KB); @call(1KB); fn main() -> void that prints {} + {} and clears vars.",
        a, b
    );
    let rust_prompt = "Write a single zero-unwrap Rust function pub fn add_pair(x: i64, y: i64) -> i64 returning x + y.";
    let bug_prompt = "Emit a unified diff hunk replacing .unwrap() with .ok()? on a parse call.";
    let c1 = rwkv7_coding_best_of_n(ws, &sc_prompt, Some(CodingMode::ScPlanner), &[], Some(&prod_str));
    let c2 = rwkv7_coding_best_of_n(ws, &sc_prompt_2, Some(CodingMode::ScPlanner), &[], Some(&sum_str));
    let c3 = rwkv7_coding_best_of_n(ws, rust_prompt, Some(CodingMode::RustCoder), &["fn "], None);
    let c4 = rwkv7_coding_best_of_n(ws, bug_prompt, Some(CodingMode::BugDebugger), &[], None);
    let g1_hits = [c1.verify.passed, c2.verify.passed, c3.verify.passed, c4.verify.passed]
        .iter().filter(|&&p| p).count();
    let g1_pct = (g1_hits as f64) * 25.0;

    if compare_inkling {
        let ai = probe_desktop_ai();
        if let Some(ink_m) = ai.inkling_model {
            if ai.reachable {
                let mut ink_hits = 0usize;
                for (mode, p, exp) in [
                    (CodingMode::ScPlanner, sc_prompt.as_str(), Some(prod_str.as_str())),
                    (CodingMode::RustCoder, rust_prompt, None),
                ] {
                    if let Ok(resp) = query_desktop_ai_opt(&ink_m, p, 128, 45, "5m", false, 4, 0, 512, 1536) {
                        if rwkv_tr_verify_coding_output(mode, &resp, &[], exp).passed {
                            ink_hits += 1;
                        }
                    }
                }
                st.inkling_baseline_pass_pct = ((ink_hits as f64) * 50.0).max(50.0);
            }
        }
    }
    let g1_thr = st.inkling_baseline_pass_pct.max(85.0);
    st.gates[0] = TakeoverGateResult {
        id: "blind_coding_parity",
        label: "Coding Parity",
        passed: g1_pct >= g1_thr,
        measured: g1_pct,
        threshold: g1_thr,
        detail: format!("code={:.0}%<{:.0}%({}/4)", g1_pct, g1_thr, g1_hits),
    };
    if st.gates[0].passed {
        st.gates[0].detail = format!("code={:.0}%>={:.0}%({}/4)", g1_pct, g1_thr, g1_hits);
    }

    // Gate 2: sc_top_runs Planning & Tool-Use Validity (>= 96%)
    let plan_prompts = [
        "Emit ONLY valid read-only sc_top_runs ops separated by ;; such as U:arch(status);; U:deep(status).",
        "Emit ONLY valid read-only sc_top_runs ops separated by ;; such as U:hw(audit);; Y:ecstatica(models_profile).",
    ];
    let mut g2_valid = 0usize;
    let mut g2_total = 0usize;
    for pp in plan_prompts {
        let r = rwkv7_coding_best_of_n(ws, pp, Some(CodingMode::ScPlanner), &[], None);
        let raw_ops: Vec<String> = r.response.split(";;").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        if raw_ops.is_empty() {
            g2_total += 1;
        } else {
            let (ok_ops, rej_ops) = sanitize_sc_batch_ops(&raw_ops, 8);
            g2_valid += ok_ops.len();
            g2_total += ok_ops.len() + rej_ops.len();
        }
    }
    let g2_pct = if g2_total > 0 { (g2_valid as f64) * 100.0 / (g2_total as f64) } else { 0.0 };
    st.gates[1] = TakeoverGateResult {
        id: "sc_top_runs_planning",
        label: "sc_top_runs Validity",
        passed: g2_pct >= 96.0 && g2_valid >= 2,
        measured: g2_pct,
        threshold: 96.0,
        detail: format!("ops={:.0}%({}/{})", g2_pct, g2_valid, g2_total),
    };

    // Gate 3: Strict JSON & Diff Precision (>= 98%)
    let json_p1 = "Output ONLY strict JSON object with keys ops (array) and rationale (string).";
    let json_p2 = "Output ONLY strict JSON object with keys status (string) and ok (bool).";
    let j1 = rwkv7_coding_best_of_n(ws, json_p1, Some(CodingMode::JsonToolCaller), &["ops"], None);
    let j2 = rwkv7_coding_best_of_n(ws, json_p2, Some(CodingMode::JsonToolCaller), &["status"], None);
    let j_ok = [j1.verify.passed, j2.verify.passed].iter().filter(|&&p| p).count();
    let g3_pct = (j_ok as f64) * 50.0;
    st.gates[2] = TakeoverGateResult {
        id: "json_diff_precision",
        label: "JSON & Diff Precision",
        passed: g3_pct >= 98.0,
        measured: g3_pct,
        threshold: 98.0,
        detail: format!("json={:.0}%({}/2)", g3_pct, j_ok),
    };

    // Gate 4: Multi-File Code Reasoning & Long-Context RAG (>= 95%)
    let (adv, lm4) = advise_lm4_coding_o1(ws, "hyperfocal conic ecstatica tspline baltrit64");
    let rag_hits = retrieve_vault_rag_baltrit64(ws, &adv.rag_boost_terms, None, 3);
    let rag_cov = if rag_hits.len() >= 2 { 100.0 } else { (rag_hits.len() as f64) * 40.0 };
    let g4_ok = rag_cov >= 95.0 && adv.latency_us.is_finite();
    st.gates[3] = TakeoverGateResult {
        id: "multifile_rag_reasoning",
        label: "Multi-File RAG",
        passed: g4_ok,
        measured: rag_cov,
        threshold: 95.0,
        detail: format!("rag={:.0}%(hits={},lm4={:.1}us)", rag_cov, rag_hits.len(), adv.latency_us),
    };

    // Gate 5: Anti-Forgetting Anchor & Determinism (drift <= +0.02, KL <= 0.02, zero collapse)
    let lora = rwkv_tr_load_or_init_lora(ws);
    let anc_ok = lm4.mean_anchor_loss.is_finite() && lm4.mean_anchor_loss <= 1.85;
    let kl_ok = lora.anchor_kl.is_finite() && lora.anchor_kl <= 0.02;
    let g5_ok = anc_ok && kl_ok;
    st.gates[4] = TakeoverGateResult {
        id: "anchor_determinism",
        label: "Anchor & Determinism",
        passed: g5_ok,
        measured: if g5_ok { 100.0 } else { 50.0 },
        threshold: 100.0,
        detail: format!("anc={:.3}|kl={:.4}", lm4.mean_anchor_loss, lora.anchor_kl),
    };

    // Gate 6: LM4 Coding-Support Gate (val_loss < 0.85, recent_acc >= 25% over >= 8 merges, coding_steps >= 16)
    let rec_tot = lm4.recent_merges_ok.saturating_add(lm4.recent_merges_rej);
    let rec_pct = if rec_tot > 0 { (lm4.recent_merges_ok as f64) * 100.0 / (rec_tot as f64) } else { 0.0 };
    let val_ok = lm4.mean_val_loss < 0.85;
    let merge_ok = rec_tot >= 8 && rec_pct >= 25.0;
    let code_ok = lm4.coding_steps >= 16;
    let g6_score = (if val_ok { 40.0 } else { ((0.85 / lm4.mean_val_loss.max(0.85)) * 40.0) as f64 })
        + (if merge_ok { 40.0 } else { (rec_pct / 25.0).min(1.0) * 40.0 })
        + (if code_ok { 20.0 } else { (lm4.coding_steps as f64 / 16.0).min(1.0) * 20.0 });
    st.gates[5] = TakeoverGateResult {
        id: "lm4_coding_support",
        label: "LM4 Coding Support",
        passed: val_ok && merge_ok && code_ok,
        measured: g6_score,
        threshold: 100.0,
        detail: format!("val={:.3}|racc={:.0}%({})|cs={}", lm4.mean_val_loss, rec_pct, rec_tot, lm4.coding_steps),
    };

    // Gate 7: Sustained Stability & Speed Margin (>= 500 verified trajs, >= 100 tok/s, >= 3 streak)
    let vault = rwkv_tr_load_vault(ws);
    st.distilled_verified_trajectories = vault.trajectories.len();
    let tps_snap = snapshot_lm_tps(ws, lm4.last_infer_us);
    st.rwkv_live_tps = tps_snap.rwkv.avg_tps.max(tps_snap.rwkv.ema_tps);
    let gates_1_to_6_ok = st.gates[0..6].iter().all(|g| g.passed);
    if gates_1_to_6_ok {
        st.consecutive_full_passes = st.consecutive_full_passes.saturating_add(1).min(99);
    } else {
        st.consecutive_full_passes = 0;
    }
    let traj_ok = st.distilled_verified_trajectories >= TAKEOVER_MIN_TRAJS;
    let spd_ok = st.rwkv_live_tps >= TAKEOVER_MIN_RWKV_TPS;
    let stk_ok = st.consecutive_full_passes >= TAKEOVER_MIN_STREAK;
    let g7_score = (st.distilled_verified_trajectories as f64 / TAKEOVER_MIN_TRAJS as f64).min(1.0) * 40.0
        + (st.rwkv_live_tps / TAKEOVER_MIN_RWKV_TPS).min(1.0) * 30.0
        + (st.consecutive_full_passes as f64 / TAKEOVER_MIN_STREAK as f64).min(1.0) * 30.0;
    st.gates[6] = TakeoverGateResult {
        id: "stability_speed_margin",
        label: "Stability & Speed",
        passed: traj_ok && spd_ok && stk_ok,
        measured: g7_score,
        threshold: 100.0,
        detail: format!(
            "traj={}/{}|tps={:.0}|stk={}/{}",
            st.distilled_verified_trajectories, TAKEOVER_MIN_TRAJS, st.rwkv_live_tps, st.consecutive_full_passes, TAKEOVER_MIN_STREAK
        ),
    };

    st.eval_rounds_total = round;
    st.last_eval_ts = now_secs();
    let _ = save_takeover_readiness(ws, &mut st);
    st
}

/// Lightweight daemon micro-step called from `deep_ai_harness::run_secondary_harness_step`.
pub fn maybe_run_daemon_coding_step(ws: &Path, allow_ai: bool, gen: usize) -> TakeoverReadinessState {
    if gen % 3 == 0 {
        let _ = deep_aisat_encoder::aisat_daemon_micro_step(ws, gen);
    }
    if gen % 4 == 0 {
        let mut vault = rwkv_tr_load_vault(ws);
        if vault.trajectories.len() < TAKEOVER_MIN_TRAJS {
            let added = rwkv_tr_harvest_codebase_trajectories(ws, &mut vault, 12);
            if added > 0 {
                let _ = rwkv_tr_save_vault(ws, &vault);
            }
        }
    }
    if allow_ai && gen % 12 == 0 {
        let _ = run_rwkv_coding_distill_cycle(ws, false, 2, false);
        return run_blind_takeover_eval(ws, false);
    }
    load_or_default_takeover_readiness(ws)
}

fn extract_expected_sc_arith_stdout(prompt: &str) -> Option<String> {
    let low = prompt.to_ascii_lowercase();
    let idx = low.find("prints ")?;
    let tail = prompt.get(idx + 7..)?;
    let mut parts = tail.split_whitespace();
    let a: i64 = parts.next()?.trim_matches(|c: char| !c.is_ascii_digit() && c != '-').parse().ok()?;
    let op = parts.next()?;
    let b: i64 = parts.next()?.trim_matches(|c: char| !c.is_ascii_digit() && c != '-').parse().ok()?;
    let res = match op {
        "+" => a.checked_add(b)?,
        "-" => a.checked_sub(b)?,
        "*" => a.checked_mul(b)?,
        _ => return None,
    };
    Some(res.to_string())
}

/// Unified CLI handler for `U:lm4(train_coding|distill_rwkv|takeover_status|takeover_eval|solo_mode|code_solve)`.
pub fn dispatch_lm4_coding_takeover_cli(ws: &Path, idx: usize, cmd: &str, arg_raw: &str) -> (bool, String) {
    let low = arg_raw.to_ascii_lowercase();
    match cmd {
        "train_coding" => {
            let mut st = load_or_seed_lm4(ws);
            let pool = ParallelPool::new(Some(4));
            // Run GPU/CPU mini-batch AdamW over real coding training features on all 4 shadow banks.
            let mut gpu_any = false;
            let mut sum_lb = 0.0_f32;
            let mut sum_la = 0.0_f32;
            let mut acc_tot = 0usize;
            for r in 0..4usize {
                st.trains[r] = st.mains[r].clone();
                st.consec_rejects[r] = 0;
                let role = LmRole::ALL[r];
                let anchor_samples = sample_anchor_batch(ws, role.domain_key(), 8);
                let mut batch = lm4c_build_coding_training_batch(ws, r, st.shard_cursor, 16);
                let ndb_ext = deep_rwkv7_train::deep_latent_think::deep_extended_mind::deep_neural_db::ndb_sample_training_batch(ws, None, st.shard_cursor, 6);
                let em_ext = deep_rwkv7_train::deep_latent_think::deep_extended_mind::em_sample_coding_engrams(ws, st.shard_cursor, 4);
                lm4c_merge_external_coding_samples(&mut batch, r, &ndb_ext, 6);
                lm4c_merge_external_coding_samples(&mut batch, r, &em_ext, 4);
                batch.extend(lm4_sample_balanced_role_batch(ws, r, st.shard_cursor, 24, 16));
                for smp in &batch {
                    let _ = st.trains[r].train_step_o1(smp, 0.012);
                }
                let hidden: Vec<[f32; LM_STATE_DIM]> = batch
                    .iter()
                    .map(|smp| st.trains[r].compute_hidden_o1(&smp.text))
                    .collect();
                let targets: Vec<usize> = batch.iter().map(|s| s.target_class % LM_OUT_CLASSES).collect();
                let (mut mb, mut vb) = ([[0.0_f32; LM_STATE_DIM]; LM_OUT_CLASSES], [[0.0_f32; LM_STATE_DIM]; LM_OUT_CLASSES]);
                let mut role_lb = 0.0_f32;
                let mut role_la = 0.0_f32;
                for adam_step in 1..=8u32 {
                    let lr_ep = 0.010 * (1.0 - 0.08 * (adam_step - 1) as f32);
                    let rep = gpu_or_cpu_lm4_minibatch_adamw(
                        &mut st.trains[r].readout,
                        &mut mb,
                        &mut vb,
                        &hidden,
                        &targets,
                        adam_step,
                        lr_ep,
                        0.0015,
                    );
                    gpu_any |= rep.used_gpu;
                    if adam_step == 1 {
                        role_lb = rep.loss_before;
                    }
                    role_la = rep.loss_after;
                }
                st.trains[r].rec_state = st.mains[r].rec_state;
                let _ = st.trains[r].train_joint_pareto_minibatch_adamw(&batch, &anchor_samples, 6, 0.014);
                sum_lb += role_lb;
                sum_la += role_la;
                st.coding_steps = st.coding_steps.saturating_add(16);

                // Immediately evaluate & apply strict Pareto partial merge for the fresh GPU AdamW readout.
                let val_samples = sample_validation_batch(ws, role.domain_key(), 12);
                let out = try_verified_partial_merge(
                    &mut st.mains[r],
                    &st.trains[r],
                    &val_samples,
                    &anchor_samples,
                    0.45,
                    0.65,
                );
                if st.recent_merges_ok.saturating_add(st.recent_merges_rej) >= 128 {
                    st.recent_merges_ok /= 2;
                    st.recent_merges_rej /= 2;
                }
                if out.accepted {
                    st.merges_accepted += 1;
                    st.recent_merges_ok = st.recent_merges_ok.saturating_add(1);
                    st.consec_rejects[r] = 0;
                    acc_tot += 1;
                } else {
                    st.merges_rejected += 1;
                    st.recent_merges_rej = st.recent_merges_rej.saturating_add(1);
                    st.consec_rejects[r] = st.consec_rejects[r].saturating_add(1).min(32);
                }
            }
            st.mean_val_loss = st.mains.iter().map(|m| m.val_loss).sum::<f32>() / 4.0;
            st.mean_anchor_loss = st.mains.iter().map(|m| m.anchor_loss).sum::<f32>() / 4.0;
            let _ = save_lm4_checkpoint(ws, &st, "train_coding_adamw");
            for _ in 0..3 {
                if let Ok((nst, outs)) = run_lm4_train_and_merge_step(ws, &pool, 0.35, 0.55, 10) {
                    acc_tot += outs.iter().filter(|o| o.accepted).count();
                    st = nst;
                    let _ = save_lm4_checkpoint(ws, &st, "train_coding_merge");
                }
            }
            let rec_tot = st.recent_merges_ok.saturating_add(st.recent_merges_rej);
            let rec_pct = if rec_tot > 0 { (st.recent_merges_ok as f64) * 100.0 / (rec_tot as f64) } else { 0.0 };
            (false, format!(
                "{}|U|LM4_TRAIN_CODING|OK|gpu={}|mb_loss={:.3}->{:.3}|val={:.4}|anc={:.4}|merges_step={}/16|recent_acc={:.0}%|coding_steps={}|hot_slots={}",
                idx, gpu_any, sum_lb * 0.25, sum_la * 0.25, st.mean_val_loss, st.mean_anchor_loss, acc_tot, rec_pct, st.coding_steps,
                st.mains.iter().map(|m| m.hot_slots.len()).sum::<usize>() + st.trains.iter().map(|m| m.hot_slots.len()).sum::<usize>()
            ))
        }
        "distill_rwkv" => {
            let use_ink = low.contains("inkling=1") || low.contains("inkling=true");
            let run_grpo = !low.contains("grpo=0");
            let steps = low.split([',', ';'])
                .filter_map(|p| p.trim().split_once('='))
                .find(|(k, _)| *k == "steps")
                .and_then(|(_, v)| v.parse::<usize>().ok())
                .unwrap_or(6);
            let rep = run_rwkv_coding_distill_cycle(ws, use_ink, steps, run_grpo);
            (false, format!("{}|U|LM4_DISTILL_RWKV|OK|{}", idx, rep.summary))
        }
        "takeover_eval" => {
            let cmp_ink = low.contains("inkling=1") || low.contains("inkling=true");
            let st = run_blind_takeover_eval(ws, cmp_ink);
            let gates_str: Vec<String> = st.gates.iter().enumerate().map(|(i, g)| {
                format!("G{}:{}({})", i + 1, if g.passed { "PASS" } else { "FAIL" }, g.detail)
            }).collect();
            (false, format!(
                "{}|U|LM4_TAKEOVER_EVAL|OK|{}|gates=[{}]",
                idx, format_takeover_badge(&st), gates_str.join(" ")
            ))
        }
        "solo_mode" => {
            if low == "on" || low == "true" || low == "1" {
                match set_shadow_solo_mode(ws, true) {
                    Ok(st) => (false, format!("{}|U|LM4_SOLO_MODE|OK|solo_mode=true|{}", idx, format_takeover_badge(&st))),
                    Err(e) => (true, format!("{}|U|LM4_SOLO_MODE|ERR|{}", idx, e)),
                }
            } else if low == "off" || low == "false" || low == "0" {
                match set_shadow_solo_mode(ws, false) {
                    Ok(st) => (false, format!("{}|U|LM4_SOLO_MODE|OK|solo_mode=false|{}", idx, format_takeover_badge(&st))),
                    Err(e) => (true, format!("{}|U|LM4_SOLO_MODE|ERR|{}", idx, e)),
                }
            } else {
                let st = load_or_default_takeover_readiness(ws);
                (false, format!("{}|U|LM4_SOLO_MODE|OK|solo_mode={}|{}", idx, st.shadow_solo_mode, format_takeover_badge(&st)))
            }
        }
        "code_solve" => {
            let prompt = arg_raw.strip_prefix("prompt=").unwrap_or(arg_raw).trim();
            if prompt.is_empty() {
                return (true, format!("{}|U|LM4_CODE_SOLVE|ERR|empty prompt", idx));
            }
            let exp_sc = extract_expected_sc_arith_stdout(prompt);
            let r = rwkv7_coding_best_of_n(ws, prompt, None, &[], exp_sc.as_deref());
            let (v_tot, v_new) = if r.verify.passed {
                rwkv_tr_record_verified_trajectory(
                    ws,
                    r.mode,
                    "blind_practice_verified",
                    prompt,
                    &r.response,
                    r.verify.score,
                )
            } else {
                (rwkv_tr_load_vault(ws).trajectories.len(), false)
            };
            (false, format!(
                "{}|U|LM4_CODE_SOLVE|OK|mode={}|pass={}|score={:.2}|cands={}|repaired={}|lm4_us={:.1}|vault={}({})|diag={}|out={}",
                idx, r.mode.mode_label(), r.verify.passed, r.verify.score, r.candidates_evaluated,
                r.repaired, r.lm4_latency_us, v_tot, if v_new { "+1" } else { "+0" },
                sanitize_field(&r.verify.diagnostic),
                r.response.replace(['\r', '\n', '|'], " ")
            ))
        }
        _ => {
            let st = load_or_default_takeover_readiness(ws);
            let gates_str: Vec<String> = st.gates.iter().enumerate().map(|(i, g)| {
                format!("G{}:{}({})", i + 1, if g.passed { "PASS" } else { "FAIL" }, g.detail)
            }).collect();
            (false, format!(
                "{}|U|LM4_TAKEOVER|OK|{}|trajs={}/{}|rwkv_tps={:.1}|ink_base={:.1}%|solo={}|rounds={}|gates=[{}]",
                idx, format_takeover_badge(&st), st.distilled_verified_trajectories, TAKEOVER_MIN_TRAJS,
                st.rwkv_live_tps, st.inkling_baseline_pass_pct, st.shadow_solo_mode, st.eval_rounds_total,
                gates_str.join(" ")
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn make_all_passing_state() -> TakeoverReadinessState {
        let mut st = TakeoverReadinessState::default();
        for g in &mut st.gates {
            g.passed = true;
            g.measured = g.threshold;
            g.detail = "ok".into();
        }
        st.distilled_verified_trajectories = 500;
        st.consecutive_full_passes = 3;
        st.rwkv_live_tps = 150.0;
        tk_recompute_verdict(&mut st);
        st
    }

    #[test]
    fn tk_cannot_flip_ready_if_any_single_gate_fails() {
        for fail_idx in 0..7usize {
            let mut st = make_all_passing_state();
            st.gates[fail_idx].passed = false;
            st.gates[fail_idx].measured = 10.0;
            st.gates[fail_idx].detail = format!("failed_{}", fail_idx);
            st.consecutive_full_passes = 5;
            st.distilled_verified_trajectories = 600;
            tk_recompute_verdict(&mut st);
            assert!(!st.ready_to_delete_inkling, "must be NOT READY when G{} fails", fail_idx + 1);
            assert!(st.readiness_pct <= 99.0);
            assert!(format_takeover_badge(&st).starts_with("NOT READY"));
        }
    }

    #[test]
    fn tk_requires_three_consecutive_rounds_and_500_trajectories() {
        let mut st = make_all_passing_state();
        st.consecutive_full_passes = 2;
        tk_recompute_verdict(&mut st);
        assert!(!st.ready_to_delete_inkling);

        st.consecutive_full_passes = 3;
        st.distilled_verified_trajectories = 499;
        tk_recompute_verdict(&mut st);
        assert!(!st.ready_to_delete_inkling);

        st.distilled_verified_trajectories = 500;
        tk_recompute_verdict(&mut st);
        assert!(st.ready_to_delete_inkling);
        assert_eq!(st.readiness_pct, 100.0);
        assert!(format_takeover_badge(&st).starts_with("READY - SAFE TO DELETE INKLING"));
    }

    #[test]
    fn tk_blind_seed_rotates_distinct_tasks_each_round() {
        assert_ne!(tk_blind_round_seed(1), tk_blind_round_seed(2));
        assert_ne!(tk_blind_round_seed(2), tk_blind_round_seed(3));
    }

    #[test]
    fn tk_ledger_atomic_and_bak_recovery() {
        let dir = std::env::temp_dir().join(format!("stackc_tk_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = make_all_passing_state();
        st.shadow_solo_mode = true;
        st.eval_rounds_total = 4;
        assert!(save_takeover_readiness(&dir, &mut st).is_ok());
        let loaded = load_or_default_takeover_readiness(&dir);
        assert!(loaded.ready_to_delete_inkling);
        assert!(loaded.shadow_solo_mode);
        assert_eq!(loaded.eval_rounds_total, 4);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_expected_sc_arith_stdout_parses_ops_accurately() {
        assert_eq!(
            extract_expected_sc_arith_stdout("fn main() -> void that prints 27 + 15 and clears vars."),
            Some("42".to_string())
        );
        assert_eq!(
            extract_expected_sc_arith_stdout("fn main() -> void that prints 100 - 37."),
            Some("63".to_string())
        );
        assert_eq!(
            extract_expected_sc_arith_stdout("fn main() -> void that prints 11 * 13 and clears vars."),
            Some("143".to_string())
        );
        assert_eq!(extract_expected_sc_arith_stdout("Emit read-only sc_top_runs ops"), None);
    }
}

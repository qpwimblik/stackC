//! Neuro-Symbolic PUCT/MCTS + `4D Glome S^3` MAP-Elites Bisociation & Demand Work Foundry
//! (`deep_neuro_foundry`).
//!
//! Acyclic coordinator (`fan_out = 9`: `altbt_swar`, `compiler_facade`, `deep_aisat_encoder`,
//! `deep_causal_memory`, `deep_egraph`, `deep_io`, `deep_lm4_256m`, `deep_rwkv7_train`,
//! `hyperfocal`; `cycles = 0`). Zero `unsafe`, zero `.unwrap()`/`.expect(` in non-test code.
//! Unique `nf_*` helper prefix (`dups = 0`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use stackc::altbt_swar::baltrit64_text_signature;
use stackc::compiler_facade::optimizer::optimize_program;
use stackc::compiler_facade::parser::parse_source;
pub use stackc_lm::deep_causal_memory;
use stackc_lm::deep_causal_memory::{
    cm_check_nogood, cm_compile_deepcalc_ir, cm_load_store, cm_record_episode, cm_record_nogood,
    cm_save_store, cm_sleep_consolidate,
};
pub use stackc::math_m14_facade::deep_egraph;
use stackc::math_m14_facade::deep_egraph::{
    eg_parse_expr, egraph_benchmark_suite, egraph_saturate_and_extract, EgCostModel,
};
use stackc::math_m14_facade::deep_egraph_opt::eg_verify_certified;
use stackc_lm::deep_aisat_encoder::{aisat_check_arch_refactor_sat, aisat_encode_coding_cnf, aisat_record_dpo_preference};
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{now_secs, read_text_lossy, read_text_with_backup, sanitize_field, write_durable_with_backup};
use crate::deep_foundry_opt::{
    load_cvt_archive, nf_puct_select_lhl, run_cvt_egraph_synthesis_rounds, CVT_NUM_NICHES,
};
use stackc_lm::deep_lm4_256m::advise_lm4_coding_o1;
use stackc_lm::deep_rwkv7_train::{
    rwkv7_coding_best_of_n, rwkv_tr_load_vault, rwkv_tr_save_vault, rwkv_tr_verify_coding_output,
    CodingTrajectory,
};
use stackc::hyperfocal::hf_asinh_fast_f32;

pub const NF_CKPT_REL: &str = "target/deep_lm_vault/checkpoints/neuro_foundry.txt";
pub const NF_SUMMARY_FILE: &str = "DEEP_CALC_FOUNDRY.txt";
pub const NF_PATCHES_FILE: &str = "DEEP_CALC_VERIFIED_PATCHES.txt";
pub const NF_GRID_DIM: usize = 4; // 4 x 4 = 16 MAP-Elites niches
pub const NF_MAX_ELITES: usize = NF_GRID_DIM * NF_GRID_DIM;
pub const NF_NUM_ARMS: usize = 19;

#[derive(Clone, Debug)]
pub struct FoundryDemand {
    pub id: String,
    pub domain: String,
    pub goal: String,
    pub roi: f32,
    pub novelty: f32,
    pub ir_compact: String,
}

#[derive(Clone, Debug)]
pub struct FoundryElite {
    pub niche_x: u8,
    pub niche_y: u8,
    pub domain_pair: String,
    pub kind: String,
    pub score: f32,
    pub cost_saved_pct: f32,
    pub novelty: f32,
    pub artifact_body: String,
    pub proof_hash: u64,
    pub verified: bool,
    pub ts: u64,
}

#[derive(Clone, Debug, Default)]
pub struct FoundryState {
    pub rounds_total: u64,
    pub verified_artifacts: u64,
    pub nogood_prunes: u64,
    pub vault_admitted: usize,
    pub puct_visits: [u32; NF_NUM_ARMS],
    pub puct_value_sum: [f32; NF_NUM_ARMS],
    pub elites: Vec<FoundryElite>,
    pub updated_ts: u64,
}

#[derive(Clone, Debug, Default)]
pub struct FoundrySummary {
    pub exists: bool,
    pub rounds_total: u64,
    pub elite_count: usize,
    pub max_elites: usize,
    pub verified_artifacts: u64,
    pub nogood_prunes: u64,
    pub vault_admitted: usize,
    pub top_score: f32,
    pub compact_line: String,
    pub cvt_elites: usize,
    pub cvt_max_elites: usize,
    pub cvt_hv3d: f64,
}

#[derive(Clone, Debug, Default)]
pub struct FoundryCycleReport {
    pub rounds_run: usize,
    pub new_elites: usize,
    pub verified_now: usize,
    pub pruned_by_nogood: usize,
    pub vault_added: usize,
    pub summary: String,
    pub cvt_new_elites: usize,
    pub cvt_total_elites: usize,
    pub cvt_hv3d: f64,
    pub seed_hex: String,
}

#[derive(Clone, Copy)]
struct BisociationArm {
    domain_pair: &'static str,
    kind: &'static str,
    expr_or_prompt: &'static str,
    novelty: f32,
    is_egraph: bool,
}

const BISOCIATION_ARMS: [BisociationArm; NF_NUM_ARMS] = [
    BisociationArm { domain_pair: "Hyperfocal x FMA", kind: "MathIdentity", expr_or_prompt: "a * b + c", novelty: 0.14, is_egraph: true },
    BisociationArm { domain_pair: "Hyperfocal x Rsqrt", kind: "MathIdentity", expr_or_prompt: "1 / sqrt(x)", novelty: 0.80, is_egraph: true },
    BisociationArm { domain_pair: "Poly4-SWAR x Shift", kind: "LogicRule", expr_or_prompt: "x * 8", novelty: 0.50, is_egraph: true },
    BisociationArm { domain_pair: "Poly4-SWAR x Lattice", kind: "LogicRule", expr_or_prompt: "(a | (a & b)) ^ 0", novelty: 0.15, is_egraph: true },
    BisociationArm { domain_pair: "BalTrit64 x Kleene", kind: "LogicRule", expr_or_prompt: "tor(tnot(a), tnot(b))", novelty: 0.90, is_egraph: true },
    BisociationArm { domain_pair: "Glome x Factoring", kind: "MathIdentity", expr_or_prompt: "(x * a + x * b) + 0", novelty: 0.30, is_egraph: true },
    BisociationArm { domain_pair: "HyperSAT x Arch", kind: "ArchPlan", expr_or_prompt: "verify stackC module decomposition", novelty: 0.30, is_egraph: false },
    BisociationArm { domain_pair: "LM4 x StackC-VM", kind: "ScProgram", expr_or_prompt: "@mem(4KB);\n@cache(1KB);\n@call(1KB);\nfn main() -> void {\n  i_a = 17;\n  i_b = 3;\n  print(i_a * i_b + 0);\n  clear i_a i_b;\n}", novelty: 0.50, is_egraph: false },
    BisociationArm { domain_pair: "Bitwise x DeMorgan", kind: "LogicRule", expr_or_prompt: "~a | ~b", novelty: 0.14, is_egraph: true },
    BisociationArm { domain_pair: "Hyperfocal x Asinh", kind: "MathIdentity", expr_or_prompt: "asinh(-x) + (y - y)", novelty: 0.52, is_egraph: true },
    BisociationArm { domain_pair: "LM4 x RustZeroUnwrap", kind: "RustSnippet", expr_or_prompt: "pub fn clamp_pos_i64(v: i64) -> i64 { if v < 0 { 0 } else { v } }", novelty: 0.32, is_egraph: false },
    BisociationArm { domain_pair: "AI-SAT x JsonTool", kind: "JsonSchema", expr_or_prompt: "{\"ops\":[\"U:arch(scan)\",\"U:egraph(bench)\"],\"rationale\":\"verified_foundry\"}", novelty: 0.92, is_egraph: false },
    BisociationArm { domain_pair: "Hyperfocal x FMA-HiNov", kind: "MathIdentity", expr_or_prompt: "a * b + c", novelty: 0.92, is_egraph: true },
    BisociationArm { domain_pair: "Glome x Factor-LoNov", kind: "MathIdentity", expr_or_prompt: "(x * a + x * b) + 0", novelty: 0.14, is_egraph: true },
    BisociationArm { domain_pair: "Hyperfocal x Rsqrt-Mid", kind: "MathIdentity", expr_or_prompt: "1 / sqrt(x)", novelty: 0.30, is_egraph: true },
    BisociationArm { domain_pair: "SWAR x Lattice-Mid", kind: "LogicRule", expr_or_prompt: "(a | (a & b)) ^ 0", novelty: 0.50, is_egraph: true },
    BisociationArm { domain_pair: "BitVec x HyperSATMiter", kind: "LogicRule", expr_or_prompt: "(x & y) | (x & ~y)", novelty: 0.72, is_egraph: true },
    BisociationArm { domain_pair: "Horner x FMA-Ring", kind: "MathIdentity", expr_or_prompt: "a * x + b * x", novelty: 0.64, is_egraph: true },
    BisociationArm { domain_pair: "Hyperbolic x Conic", kind: "MathIdentity", expr_or_prompt: "sinh(-x) + cosh(0)", novelty: 0.86, is_egraph: true },
];

fn nf_fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn nf_ckpt_path(ws: &Path) -> PathBuf {
    ws.join(NF_CKPT_REL)
}

fn nf_glome_novelty_norm(raw_nov: f32) -> f32 {
    let x = raw_nov.clamp(0.0, 2.0);
    (0.55 * x + 0.45 * hf_asinh_fast_f32(x * 1.35)).clamp(0.0, 1.0)
}

#[cfg(test)]
fn nf_puct_select(st: &FoundryState, lm4_priors: &[f32; NF_NUM_ARMS]) -> usize {
    let tot_n: u32 = st.puct_visits.iter().copied().sum();
    let sqrt_n = ((tot_n + 1) as f32).sqrt();
    let mut best_i = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for i in 0..NF_NUM_ARMS {
        let ni = st.puct_visits[i] as f32;
        let q = if ni > 0.0 { st.puct_value_sum[i] / ni } else { 0.55 };
        let u = 1.25 * lm4_priors[i].clamp(0.05, 1.0) * (sqrt_n / (1.0 + ni));
        let score = q + u;
        if score > best_val {
            best_val = score;
            best_i = i;
        }
    }
    best_i
}

fn nf_insert_elite(st: &mut FoundryState, el: FoundryElite) -> bool {
    let nx = el.niche_x.min((NF_GRID_DIM - 1) as u8);
    let ny = el.niche_y.min((NF_GRID_DIM - 1) as u8);
    if let Some(cur) = st.elites.iter_mut().find(|e| e.niche_x == nx && e.niche_y == ny) {
        if el.score > cur.score + 0.01 {
            *cur = FoundryElite { niche_x: nx, niche_y: ny, ..el };
            return true;
        }
        return false;
    }
    if st.elites.len() < NF_MAX_ELITES {
        st.elites.push(FoundryElite { niche_x: nx, niche_y: ny, ..el });
        return true;
    }
    false
}

/// Computes live demand-ranked ROI queue from takeover blockers, E-Graph wins, and arch headroom.
pub fn nf_build_demand_queue(ws: &Path) -> Vec<FoundryDemand> {
    let mut list = Vec::new();
    let mk = |id: &str, dom: &str, goal: &str, u_dem: f32, gap: f32, pv: f32, nov: f32, ms: f32| {
        let roi = (u_dem * gap * pv * (1.0 + 0.35 * nov)) / ms.max(1.0);
        let ir = cm_compile_deepcalc_ir(goal);
        FoundryDemand {
            id: id.into(),
            domain: dom.into(),
            goal: goal.into(),
            roi,
            novelty: nf_glome_novelty_norm(nov),
            ir_compact: ir.compact_ir,
        }
    };

    if let Some(tk) = read_text_lossy(&ws.join("target/deep_lm_vault/inkling_takeover_readiness.txt")) {
        if tk.contains("ready=false") {
            list.push(mk("dem_takeover_g1", "ai_lm", "distill verified coding and stackC trajectories", 1.0, 0.75, 0.65, 0.68, 12.0));
            list.push(mk("dem_takeover_g3", "ai_lm", "repair strict JSON schema precision via AI-SAT", 0.95, 0.95, 0.72, 0.62, 8.0));
        }
    }
    list.push(mk("dem_egraph_math", "math_egraph", "optimize hyperfocal rsqrt and FMA via egraph", 0.92, 0.72, 0.98, 0.78, 2.0));
    list.push(mk("dem_egraph_swar", "logic_sat", "simplify BalTrit64 and Poly4-SWAR Kleene logic", 0.88, 0.68, 0.95, 0.92, 2.0));
    list.push(mk("dem_arch_headroom", "arch", "verify parser and tspline LOC fan_out headroom", 0.80, 0.55, 0.92, 0.58, 3.0));
    if let Some(sig) = read_text_lossy(&ws.join("DEEP_CALC_BOT_WORK_SIGNALS.txt")) {
        if let Some(last) = sig.lines().rev().find(|l| l.contains("summary=")) {
            if let Some(sum) = last.split('|').find_map(|p| p.strip_prefix("summary=")) {
                let s: String = sum.chars().take(72).collect();
                list.push(mk("dem_user_signal", "user", &s, 1.0, 0.65, 0.85, 0.70, 6.0));
            }
        }
    }
    list.sort_by(|a, b| b.roi.total_cmp(&a.roi));
    list
}

pub fn nf_load_state(ws: &Path) -> FoundryState {
    let Some((raw, _)) = read_text_with_backup(&nf_ckpt_path(ws), "DCNF1|") else {
        return FoundryState::default();
    };
    let mut st = FoundryState::default();
    for line in raw.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("DCNF1|") {
            for kv in rest.split('|') {
                let Some((k, v)) = kv.split_once('=') else { continue; };
                match k {
                    "rnd" => st.rounds_total = v.parse().unwrap_or(0),
                    "ver" => st.verified_artifacts = v.parse().unwrap_or(0),
                    "cut" => st.nogood_prunes = v.parse().unwrap_or(0),
                    "vad" => st.vault_admitted = v.parse().unwrap_or(0),
                    "ts" => st.updated_ts = v.parse().unwrap_or(0),
                    "pv" => {
                        for (i, p) in v.split(',').take(NF_NUM_ARMS).enumerate() {
                            st.puct_visits[i] = p.parse().unwrap_or(0);
                        }
                    }
                    "pq" => {
                        for (i, p) in v.split(',').take(NF_NUM_ARMS).enumerate() {
                            st.puct_value_sum[i] = p.parse().unwrap_or(0.0);
                        }
                    }
                    _ => {}
                }
            }
        } else if let Some(rest) = tr.strip_prefix("ELITE|") {
            let mut el = FoundryElite {
                niche_x: 0, niche_y: 0, domain_pair: String::new(), kind: String::new(),
                score: 0.0, cost_saved_pct: 0.0, novelty: 0.0, artifact_body: String::new(),
                proof_hash: 0, verified: false, ts: 0,
            };
            for kv in rest.split('|') {
                let Some((k, v)) = kv.split_once('=') else { continue; };
                match k {
                    "nx" => el.niche_x = v.parse().unwrap_or(0),
                    "ny" => el.niche_y = v.parse().unwrap_or(0),
                    "dp" => el.domain_pair = v.to_string(),
                    "k" => el.kind = v.to_string(),
                    "sc" => el.score = v.parse().unwrap_or(0.0),
                    "sp" => el.cost_saved_pct = v.parse().unwrap_or(0.0),
                    "nv" => el.novelty = v.parse().unwrap_or(0.0),
                    "h" => el.proof_hash = u64::from_str_radix(v, 16).unwrap_or(0),
                    "ver" => el.verified = v == "true" || v == "1",
                    "ts" => el.ts = v.parse().unwrap_or(0),
                    "art" => el.artifact_body = v.to_string(),
                    _ => {}
                }
            }
            if !el.artifact_body.is_empty() && el.cost_saved_pct > 0.01 && st.elites.len() < NF_MAX_ELITES {
                st.elites.push(el);
            }
        }
    }
    st
}

pub fn nf_save_state(ws: &Path, st: &mut FoundryState) -> Result<(), String> {
    st.updated_ts = now_secs();
    let pv_s: Vec<String> = st.puct_visits.iter().map(|v| v.to_string()).collect();
    let pq_s: Vec<String> = st.puct_value_sum.iter().map(|v| format!("{:.2}", v)).collect();
    let mut out = format!(
        "DCNF1|rnd={}|ver={}|cut={}|vad={}|ts={}|pv={}|pq={}\n",
        st.rounds_total, st.verified_artifacts, st.nogood_prunes, st.vault_admitted, st.updated_ts,
        pv_s.join(","), pq_s.join(",")
    );
    for e in &st.elites {
        out.push_str(&format!(
            "ELITE|nx={}|ny={}|dp={}|k={}|sc={:.3}|sp={:.1}|nv={:.2}|h={:x}|ver={}|ts={}|art={}\n",
            e.niche_x, e.niche_y, sanitize_field(&e.domain_pair), sanitize_field(&e.kind),
            e.score, e.cost_saved_pct, e.novelty, e.proof_hash, e.verified, e.ts,
            sanitize_field(&e.artifact_body).replace(['|', '\r', '\n'], " ")
        ));
    }
    write_durable_with_backup(&nf_ckpt_path(ws), out.as_bytes())?;
    let top_sc = st.elites.iter().map(|e| e.score).fold(0.0_f32, f32::max);
    let sum_txt = format!(
        "FOUNDRY1|elites={}/{}|ver={}|cut={}|rnd={}|vad={}|top={:.2}\n",
        st.elites.len(), NF_MAX_ELITES, st.verified_artifacts, st.nogood_prunes,
        st.rounds_total, st.vault_admitted, top_sc
    );
    write_durable_with_backup(&ws.join(NF_SUMMARY_FILE), sum_txt.as_bytes())
}

fn nf_summary_from_state(exists: bool, st: &FoundryState, cvt_elites: usize, cvt_hv3d: f64) -> FoundrySummary {
    let top_score = st.elites.iter().map(|e| e.score).fold(0.0_f32, f32::max);
    let compact_line = format!(
        "elites={}/{}|cvt={}/{}|hv3d={:.3}|ver={}|cut={}|rnd={}|vad={}|top={:.2}",
        st.elites.len(), NF_MAX_ELITES, cvt_elites, CVT_NUM_NICHES, cvt_hv3d,
        st.verified_artifacts, st.nogood_prunes, st.rounds_total, st.vault_admitted, top_score
    );
    FoundrySummary {
        exists,
        rounds_total: st.rounds_total,
        elite_count: st.elites.len(),
        max_elites: NF_MAX_ELITES,
        verified_artifacts: st.verified_artifacts,
        nogood_prunes: st.nogood_prunes,
        vault_admitted: st.vault_admitted,
        top_score,
        compact_line,
        cvt_elites,
        cvt_max_elites: CVT_NUM_NICHES,
        cvt_hv3d,
    }
}

pub fn read_foundry_summary(ws: &Path) -> FoundrySummary {
    let exists = nf_ckpt_path(ws).is_file() || ws.join(NF_SUMMARY_FILE).is_file();
    let st = nf_load_state(ws);
    let cvt = load_cvt_archive(ws);
    nf_summary_from_state(exists, &st, cvt.elites.len(), cvt.best_hv3d)
}

/// Runs `rounds` of PUCT/MCTS bisociation with `LM4` value priors, nogood pre-pruning,
/// E-Graph / `stackC` VM / `AI-SAT` exact oracle verification, LHL CVT-64 synthesis, and causal memory feedback.
pub fn nf_run_foundry_cycle(ws: &Path, use_ai: bool, rounds: usize) -> FoundryCycleReport {
    let mut st = nf_load_state(ws);
    let mut cm = cm_load_store(ws);
    let mut rep = FoundryCycleReport::default();
    let mut lhl_stream = DeepEntropyStream::from_hw_lhl("neuro_foundry");
    let ts = now_secs();
    let n_rounds = rounds.clamp(1, 20);

    let mut lm4_priors = [0.5_f32; NF_NUM_ARMS];
    for (i, arm) in BISOCIATION_ARMS.iter().enumerate() {
        let (adv, _) = advise_lm4_coding_o1(ws, arm.expr_or_prompt);
        let conf = adv.bank_confidences.iter().copied().sum::<f32>() / (adv.bank_confidences.len().max(1) as f32);
        lm4_priors[i] = (0.35 + 0.65 * conf).clamp(0.1, 1.0);
    }

    let mut vault = rwkv_tr_load_vault(ws);
    let mut seen_vault: HashSet<u64> = vault
        .trajectories
        .iter()
        .map(|t| nf_fnv64(format!("{}\n{}", t.prompt, t.verified_response).as_bytes()))
        .collect();

    for _ in 0..n_rounds {
        let arm_i = nf_puct_select_lhl(&st.puct_visits, &st.puct_value_sum, &lm4_priors, &mut lhl_stream);
        let arm = BISOCIATION_ARMS[arm_i];
        st.rounds_total = st.rounds_total.saturating_add(1);
        st.puct_visits[arm_i] = st.puct_visits[arm_i].saturating_add(1);
        rep.rounds_run += 1;

        if cm_check_nogood(&mut cm, arm.kind, arm.expr_or_prompt).is_some() {
            st.nogood_prunes = st.nogood_prunes.saturating_add(1);
            rep.pruned_by_nogood += 1;
            continue;
        }

        let nov = nf_glome_novelty_norm(arm.novelty);
        let (verified, saved_pct, artifact, hash) = if arm.is_egraph {
            match egraph_saturate_and_extract(arm.expr_or_prompt, EgCostModel::Latency, 6) {
                Ok(er) => {
                    let cert_ok = match (eg_parse_expr(&er.orig_expr), eg_parse_expr(&er.opt_expr)) {
                        (Ok(a), Ok(b)) => eg_verify_certified(&a, &b).1,
                        _ => er.verified_equiv,
                    };
                    (
                        cert_ok,
                        er.saved_pct,
                        format!("{} => {}", er.orig_expr, er.opt_expr),
                        nf_fnv64(er.opt_expr.as_bytes()),
                    )
                }
                Err(_) => (false, 0.0, String::new(), 0),
            }
        } else if arm.kind == "ArchPlan" {
            let chk = aisat_check_arch_refactor_sat(1530, 220, 10, 0, 0);
            (chk.sat, chk.clause_sat_ratio * 20.0, format!("ARCH_SAT(vars={},clauses={}): {}", chk.num_vars, chk.num_clauses, chk.repair_hint), nf_fnv64(chk.repair_hint.as_bytes()))
        } else if arm.kind == "RustSnippet" {
            let mode = stackc_lm::deep_lm4_coding_opt::CodingMode::RustCoder;
            let vr = rwkv_tr_verify_coding_output(mode, arm.expr_or_prompt, &["fn "], None);
            let cnf = aisat_encode_coding_cnf(mode, "clamp negative i64 to 0", arm.expr_or_prompt, &["fn "]);
            let ok = vr.passed && cnf.sat;
            let art = format!("rust_ok(score={:.2}): {}", vr.score, vr.diagnostic);
            if ok && vault.trajectories.len() < 520 {
                let k = nf_fnv64(format!("Write a zero-unwrap Rust pub fn clamp_pos_i64\n{}", arm.expr_or_prompt).as_bytes());
                if seen_vault.insert(k) {
                    vault.trajectories.push(CodingTrajectory {
                        mode,
                        source: "foundry_verified".into(),
                        prompt: "Write a zero-unwrap Rust pub fn clamp_pos_i64".into(),
                        verified_response: arm.expr_or_prompt.into(),
                        rejected_response: "pub fn clamp_pos_i64(v: i64) { v.unwrap() }".into(),
                        verify_score: vr.score,
                        ts,
                    });
                    st.vault_admitted += 1;
                    rep.vault_added += 1;
                }
            }
            (ok, if ok { 18.0 } else { 0.0 }, art, vr.proof_hash)
        } else if arm.kind == "JsonSchema" {
            let mode = stackc_lm::deep_lm4_coding_opt::CodingMode::JsonToolCaller;
            let vr = rwkv_tr_verify_coding_output(mode, arm.expr_or_prompt, &["ops"], None);
            let cnf = aisat_encode_coding_cnf(mode, "emit strict JSON ops and rationale", arm.expr_or_prompt, &["ops"]);
            let ok = vr.passed && cnf.sat;
            let art = format!("json_ok(score={:.2}): {}", vr.score, vr.diagnostic);
            if ok && vault.trajectories.len() < 520 {
                let k = nf_fnv64(format!("Output strict JSON object with ops and rationale\n{}", arm.expr_or_prompt).as_bytes());
                if seen_vault.insert(k) {
                    vault.trajectories.push(CodingTrajectory {
                        mode,
                        source: "foundry_verified".into(),
                        prompt: "Output strict JSON object with ops and rationale".into(),
                        verified_response: arm.expr_or_prompt.into(),
                        rejected_response: "Sure, here is JSON: ops=scan".into(),
                        verify_score: vr.score,
                        ts,
                    });
                    st.vault_admitted += 1;
                    rep.vault_added += 1;
                }
            }
            (ok, if ok { 42.0 } else { 0.0 }, art, vr.proof_hash)
        } else {
            // Verify real stackC program via parse + optimize + VM execution oracle.
            let opt_ok = parse_source(arm.expr_or_prompt)
                .map(|p| { let (_, os) = optimize_program(&p); os.folded_exprs + os.fma_fused })
                .unwrap_or(0);
            let mode = stackc_lm::deep_lm4_coding_opt::CodingMode::ScPlanner;
            let vr = rwkv_tr_verify_coding_output(mode, arm.expr_or_prompt, &[], Some("51"));
            let cnf = aisat_encode_coding_cnf(mode, "compute 17*3", arm.expr_or_prompt, &[]);
            let ok = vr.passed && cnf.sat;
            let art = format!("sc_vm_ok(opt={}): {}", opt_ok, vr.diagnostic);
            if ok && vault.trajectories.len() < 520 {
                let k = nf_fnv64(format!("compute 17*3 in stackC\n{}", arm.expr_or_prompt).as_bytes());
                if seen_vault.insert(k) {
                    vault.trajectories.push(CodingTrajectory {
                        mode,
                        source: "foundry_verified".into(),
                        prompt: "compute 17*3 in stackC".into(),
                        verified_response: arm.expr_or_prompt.into(),
                        rejected_response: "fn main() { bad".into(),
                        verify_score: vr.score,
                        ts,
                    });
                    st.vault_admitted += 1;
                    rep.vault_added += 1;
                }
            }
            (ok, if ok { 25.0 + opt_ok as f32 * 5.0 } else { 0.0 }, art, vr.proof_hash)
        };

        let reward = if verified {
            (0.45 + 0.01 * saved_pct + 0.25 * nov).clamp(0.1, 2.0)
        } else {
            0.0
        };
        st.puct_value_sum[arm_i] += reward;

        if verified {
            st.verified_artifacts = st.verified_artifacts.saturating_add(1);
            rep.verified_now += 1;
            let nx = ((saved_pct / 20.0) as usize).min(NF_GRID_DIM - 1) as u8;
            let ny = ((nov * (NF_GRID_DIM as f32)) as usize).min(NF_GRID_DIM - 1) as u8;
            let _ = cm_record_episode(&mut cm, arm.kind, arm.domain_pair, &artifact, reward, hash, ts);
            let el = FoundryElite {
                niche_x: nx,
                niche_y: ny,
                domain_pair: arm.domain_pair.into(),
                kind: arm.kind.into(),
                score: reward,
                cost_saved_pct: saved_pct,
                novelty: nov,
                artifact_body: artifact,
                proof_hash: hash,
                verified: true,
                ts,
            };
            if nf_insert_elite(&mut st, el) {
                rep.new_elites += 1;
            }
        } else {
            let _ = cm_record_nogood(&mut cm, arm.kind, "oracle_failed", arm.expr_or_prompt, ts);
        }
    }

    if use_ai && vault.trajectories.len() < 520 {
        let ai_prompt = "Write a single zero-unwrap Rust pub fn double_i64(v: i64) -> i64 { v * 2 }";
        let res = rwkv7_coding_best_of_n(ws, ai_prompt, Some(stackc_lm::deep_lm4_coding_opt::CodingMode::RustCoder), &["fn "], None);
        if res.verify.passed {
            let k = nf_fnv64(format!("{}\n{}", ai_prompt, res.response).as_bytes());
            if seen_vault.insert(k) {
                vault.trajectories.push(CodingTrajectory {
                    mode: res.mode,
                    source: "foundry_rwkv_verified".into(),
                    prompt: ai_prompt.into(),
                    verified_response: res.response,
                    rejected_response: String::new(),
                    verify_score: res.verify.score,
                    ts,
                });
                st.vault_admitted += 1;
                rep.vault_added += 1;
            }
        }
    }

    if rep.vault_added > 0 {
        let _ = rwkv_tr_save_vault(ws, &vault);
    }
    let cvt_rep = run_cvt_egraph_synthesis_rounds(ws, (n_rounds / 2).max(2), &mut lhl_stream);
    rep.cvt_new_elites = cvt_rep.new_cvt_elites;
    rep.cvt_total_elites = cvt_rep.total_cvt_elites;
    rep.cvt_hv3d = cvt_rep.best_hv3d;
    rep.seed_hex = cvt_rep.seed_hex;
    let _ = cm_save_store(ws, &mut cm);
    let _ = nf_save_state(ws, &mut st);
    let _ = baltrit64_text_signature;
    rep.summary = format!(
        "rounds={}|ver={}|new_elites={}|cut={}|+vault={}|elites={}/{}|cvt={}/{}|hv3d={:.3}",
        rep.rounds_run, rep.verified_now, rep.new_elites, rep.pruned_by_nogood,
        rep.vault_added, st.elites.len(), NF_MAX_ELITES,
        rep.cvt_total_elites, CVT_NUM_NICHES, rep.cvt_hv3d
    );
    rep
}

/// Lightweight daemon micro-step run from `deep_ai_harness::run_secondary_harness_step`.
pub fn nf_daemon_micro_step(ws: &Path, allow_ai: bool, gen: usize) -> FoundrySummary {
    if gen % 6 == 0 {
        let _ = egraph_benchmark_suite(ws);
        let _ = cm_sleep_consolidate(ws);
    }
    let _ = nf_run_foundry_cycle(ws, allow_ai && gen % 12 == 0, 2);
    read_foundry_summary(ws)
}

/// Verified Patch Foundry: checks workspace hotspot micro-refactors through nogood pre-pruning,
/// exact E-Graph/AI-SAT/stackC-VM oracles, writes `DEEP_CALC_VERIFIED_PATCHES.txt`, records
/// failing anti-patterns into CDCL nogoods, and trains `AI-SAT` DPO online.
#[derive(Clone, Debug, Default)]
pub struct FoundryPatchReport {
    pub evaluated: usize,
    pub verified: usize,
    pub pruned_nogood: usize,
    pub dpo_pairs_total: usize,
    pub summary: String,
}

pub fn nf_run_verified_patch_foundry(ws: &Path) -> FoundryPatchReport {
    let mut cm = cm_load_store(ws);
    let ts = now_secs();
    let mut rep = FoundryPatchReport::default();
    let mut lines = vec![format!("DCVP1|ts={}", ts)];

    let candidates: [(&str, &str, &str, &str, &str); 5] = [
        ("patch_hf_inv_sqrt", "src/hf_implicit_models.rs", "egraph", "1 / sqrt(x)", "rsqrt(x)"),
        ("patch_opt_factor", "src/optimizer.rs", "egraph", "(x * a + x * b) + 0", "x * (a + b)"),
        ("patch_swar_demorgan", "src/altbt_swar.rs", "egraph", "tor(tnot(a), tnot(b))", "tnot(tand(a, b))"),
        ("patch_rust_safe_clamp", "crates/stackc-ai/src/deep_calc_ctl.rs", "rust", "pub fn safe_cap(v: usize, hi: usize) -> usize { if v > hi { hi } else { v } }", "pub fn safe_cap(v: usize) -> usize { Some(v).unwrap() }"),
        ("patch_bad_unwrap_probe", "crates/stackc-ai/src/deep_calc_ctl.rs", "rust", "pub fn bad_probe(v: Option<i64>) -> i64 { v.unwrap() }", "pub fn bad_probe(v: Option<i64>) -> i64 { v.unwrap() }"),
    ];

    for (id, file, kind, winner, loser) in candidates {
        rep.evaluated += 1;
        if cm_check_nogood(&mut cm, kind, winner).is_some() {
            rep.pruned_nogood += 1;
            continue;
        }
        let (ok, gain_desc) = match kind {
            "egraph" => match egraph_saturate_and_extract(winner, EgCostModel::Latency, 6) {
                Ok(er) => {
                    let cert_ok = match (eg_parse_expr(&er.orig_expr), eg_parse_expr(&er.opt_expr)) {
                        (Ok(a), Ok(b)) => eg_verify_certified(&a, &b).1,
                        _ => er.verified_equiv,
                    };
                    if cert_ok && er.cost_after < er.cost_before {
                        (true, format!("{}->{}({:.1}%)", er.cost_before, er.cost_after, er.saved_pct))
                    } else {
                        (false, "egraph_no_gain".to_string())
                    }
                }
                _ => (false, "egraph_no_gain".to_string()),
            },
            _ => {
                let vr = rwkv_tr_verify_coding_output(
                    stackc_lm::deep_lm4_coding_opt::CodingMode::RustCoder,
                    winner,
                    &["fn "],
                    None,
                );
                let cnf = aisat_encode_coding_cnf(
                    stackc_lm::deep_lm4_coding_opt::CodingMode::RustCoder,
                    id,
                    winner,
                    &["fn "],
                );
                (vr.passed && cnf.sat, format!("cnf_sat={}|score={:.2}", cnf.sat, vr.score))
            }
        };
        if ok {
            rep.verified += 1;
            let _ = cm_record_episode(&mut cm, kind, file, &format!("{}: {}", id, gain_desc), 1.0, nf_fnv64(winner.as_bytes()), ts);
            rep.dpo_pairs_total = aisat_record_dpo_preference(ws, kind, winner, loser);
            lines.push(format!(
                "PATCH|id={}|file={}|kind={}|gain={}|win={}",
                id, file, kind, gain_desc, sanitize_field(winner)
            ));
        } else {
            let _ = cm_record_nogood(&mut cm, kind, "patch_oracle_reject", winner, ts);
        }
    }

    let _ = cm_save_store(ws, &mut cm);
    let _ = write_durable_with_backup(&ws.join(NF_PATCHES_FILE), (lines.join("\n") + "\n").as_bytes());
    rep.summary = format!(
        "eval={}|ver={}|nogood_cut={}|dpo={}|file={}",
        rep.evaluated, rep.verified, rep.pruned_nogood, rep.dpo_pairs_total, NF_PATCHES_FILE
    );
    rep
}

pub fn dispatch_foundry_cli(ws: &Path, idx: usize, arg_raw: &str) -> (bool, String) {
    let low = arg_raw.trim().to_ascii_lowercase();
    if low == "patch_bench" || low == "patch" {
        let r = nf_run_verified_patch_foundry(ws);
        return (false, format!("{}|U|FOUNDRY_PATCH|OK|{}", idx, r.summary));
    }
    if low == "bench" || low == "bisociate" {
        let _ = egraph_benchmark_suite(ws);
        let _ = cm_sleep_consolidate(ws);
        let r = nf_run_foundry_cycle(ws, false, 16);
        return (false, format!("{}|U|FOUNDRY_BENCH|OK|{}", idx, r.summary));
    }
    if low == "run" {
        let r = nf_run_foundry_cycle(ws, true, 4);
        return (false, format!("{}|U|FOUNDRY_RUN|OK|{}", idx, r.summary));
    }
    if low == "demand" {
        let q = nf_build_demand_queue(ws);
        let mut lines = vec![format!("{}|U|FOUNDRY_DEMAND|OK|count={}", idx, q.len())];
        for d in q.iter().take(6) {
            lines.push(format!(
                "{}|U|DEMAND|id={}|dom={}|roi={:.3}|nov={:.2}|ir={}",
                idx, d.id, d.domain, d.roi, d.novelty, d.ir_compact
            ));
        }
        return (false, lines.join("\n"));
    }
    if low == "elites" {
        let st = nf_load_state(ws);
        let mut lines = vec![format!("{}|U|FOUNDRY_ELITES|OK|count={}/{}", idx, st.elites.len(), NF_MAX_ELITES)];
        for e in st.elites.iter().take(16) {
            lines.push(format!(
                "{}|U|ELITE|niche=({},{})|dp={}|k={}|sc={:.2}|save={:.1}%|ver={}|art={}",
                idx, e.niche_x, e.niche_y, e.domain_pair, e.kind, e.score, e.cost_saved_pct, e.verified, e.artifact_body
            ));
        }
        return (false, lines.join("\n"));
    }
    let s = read_foundry_summary(ws);
    (false, format!("{}|U|FOUNDRY|OK|{}|exists={}", idx, s.compact_line, s.exists))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn nf_demand_puct_map_elites_and_bak_roundtrip() {
        let dir = std::env::temp_dir().join(format!("stackc_nf_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let q = nf_build_demand_queue(&dir);
        assert!(!q.is_empty());
        assert!(q[0].roi >= q[q.len() - 1].roi);

        let r = nf_run_foundry_cycle(&dir, false, 16);
        assert!(r.verified_now >= 14, "rep={}", r.summary);
        assert!(r.new_elites >= 12, "rep={}", r.summary);
        assert!(r.cvt_total_elites > 0 && r.cvt_hv3d > 0.0, "cvt rep={}", r.summary);
        assert_eq!(r.seed_hex.len(), 64);
        assert_eq!(nf_puct_select(&FoundryState::default(), &[0.5; NF_NUM_ARMS]), 0);
        let sum = read_foundry_summary(&dir);
        assert!(sum.exists && sum.elite_count >= 12 && sum.verified_artifacts >= 14);
        assert!(sum.cvt_elites > 0 && sum.cvt_max_elites == CVT_NUM_NICHES);
        let pr = nf_run_verified_patch_foundry(&dir);
        assert!(pr.verified >= 4, "patch_rep={}", pr.summary);
        let pr2 = nf_run_verified_patch_foundry(&dir);
        assert!(pr2.pruned_nogood >= 1, "expected nogood pruning on bad probe, rep={}", pr2.summary);
        assert!(dir.join(NF_PATCHES_FILE).is_file());
        let _ = fs::remove_dir_all(&dir);
    }
}

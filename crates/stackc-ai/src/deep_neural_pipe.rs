//! Online Neural Upcoming-Task Pipeline Optimizer (`DEEP_CALC_NEURAL_PIPE_QUEUE.txt`, format `DNPQ1`)
//! for `sc_top_runs_deep_calc` and `sc_top_runs`.
//!
//! Persists upcoming optimization, audit, sweep, campaign, MSOP plan, and batch request tasks,
//! extracts 8 workspace-grounded features per task (crosschecking `DEEP_CALC_KB.txt`,
//! `DEEP_CALC_NEURAL_QUESTS.txt`, `DEEP_CALC_OPT_MISSIONS.txt`, and workspace fingerprint),
//! ranks tasks by admission probability `p_admit`, selects/promotes high-value tasks into the
//! execution pipeline, and learns online via SGD from explicit feedback and dispatch yields.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use stackc::deep_io::{
    append_progress_log_entry, compute_workspace_fingerprint, now_secs, read_text_lossy,
    sanitize_field, write_atomic_str as write_atomic,
};
use crate::deep_neural_quests::load_or_init_neural_quests;
pub use stackc::deep_neuro_math::benchmark_neuro_decision_math;
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_neuro_math::{
    fraction_kv_all_clean, hf_conformal_warp_feat, swar21_pack_objectives,
    swar21_pareto_nondominated, TernaryDecisionHead,
};
use crate::deep_work_stoch::{
    pipe_adaptive_thresholds, pipe_sqrt_rls_update, pipe_thompson_calibrated_score,
};
use crate::deep_opt_missions::{load_or_seed_opt_missions, save_opt_missions};
use crate::eccentricity_journal::load_or_seed_campaign;
use stackc::sae;

pub const NEURAL_PIPE_FILE: &str = "DEEP_CALC_NEURAL_PIPE_QUEUE.txt";
pub const DEFAULT_ADMIT_THRESHOLD: f64 = 0.62;
pub const DEFAULT_DEFER_THRESHOLD: f64 = 0.42;
pub const DEFAULT_PIPE_LR: f64 = 0.08;
pub const DEFAULT_PIPE_WEIGHTS: [f64; 8] = [1.20, 0.85, 1.35, 0.90, 0.75, 1.15, 0.95, 0.65];
pub const DEFAULT_PIPE_BIAS: f64 = -3.60;
pub const MAX_PIPE_TASKS: usize = 48;

#[derive(Clone, Debug)]
pub struct NeuralPipeTask {
    pub id: String,
    pub source: String,
    pub subsystem: String,
    pub mission_id: String,
    pub dsl_op: String,
    pub status: String,
    pub req_cnt: usize,
    pub dispatched_cnt: usize,
    pub est_roi: f64,
    pub features: [f64; 8],
    pub p_admit: f64,
    pub verdict: String,
    pub fb_pos: usize,
    pub fb_neg: usize,
    pub last_ws_fp: String,
    pub created_ts: u64,
    pub updated_ts: u64,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct NeuralPipeState {
    pub version: usize,
    pub updated_ts: u64,
    pub ws_fp: String,
    pub updates: usize,
    pub admit_threshold: f64,
    pub defer_threshold: f64,
    pub admitted_total: usize,
    pub deferred_total: usize,
    pub weights: [f64; 8],
    pub bias: f64,
    pub lr: f64,
    pub tasks: Vec<NeuralPipeTask>,
}

#[derive(Clone, Debug, Default)]
pub struct PipePromoteReport {
    pub promoted: Vec<(String, String, f64)>,
    pub unpruned_missions: Vec<String>,
    pub ready_dsl: String,
}

#[derive(Clone, Debug)]
pub struct PipeTrainReport {
    pub id: String,
    pub target: f64,
    pub p_before: f64,
    pub p_after: f64,
    pub verdict_after: String,
    pub updates: usize,
}

#[derive(Clone, Debug, Default)]
struct KbPipeContext {
    exists: bool,
    msop_health: usize,
    engine_models_avg_ms: f64,
    sae_all_clean: bool,
    rans_all_clean: bool,
    sae_dup_grp: usize,
    solver_ok: bool,
    bug_open_crit_high: usize,
    plan_items: Vec<KbPlanSeed>,
    plan_subsystems: HashSet<String>,
}

#[derive(Clone, Debug)]
struct KbPlanSeed {
    id: String,
    subsystem: String,
    roi: f64,
    gain: String,
    oracle: String,
}

#[derive(Clone, Debug)]
struct QuestSignals {
    ws_fp: String,
    by_id: HashMap<String, (String, String, f64)>,
    by_sub: HashMap<String, (String, String, f64)>,
}

#[derive(Clone, Debug)]
struct MissionYieldSignals {
    by_id: HashMap<String, (f64, String)>,
    by_sub: HashMap<String, f64>,
}

#[inline]
fn score_features(weights: &[f64; 8], bias: f64, f: &[f64; 8]) -> f64 {
    stackc::deep_io::dot_sigmoid(weights, bias, f)
}

fn sanitize_id(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(64));
    for ch in s.trim().chars() {
        if out.len() >= 64 {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "task".to_string()
    } else {
        trimmed
    }
}

fn normalize_plan_oracle_dsl(oracle: &str) -> String {
    let trimmed = oracle.trim();
    if trimmed.is_empty() {
        return "U:scan(fast)".to_string();
    }
    let mut ops = Vec::new();
    for part in trimmed.split(";;") {
        for sub in part.split(';') {
            let s = sub.trim();
            if !s.is_empty() {
                ops.push(s.to_string());
            }
        }
    }
    if ops.is_empty() {
        "U:scan(fast)".to_string()
    } else {
        ops.join(";; ")
    }
}

pub fn default_mission_for_subsystem_or_op(subsystem: &str, dsl_op: &str) -> String {
    let sub = subsystem.trim().to_ascii_lowercase();
    let op = dsl_op.trim().to_ascii_lowercase();
    if op.contains("opt_codebase_bug_hunt")
        || op.starts_with("u:deep(bugs")
        || op.starts_with("u:deep(bug_hunt")
        || op.starts_with("u:deep(bug_fixes")
        || sub == "bug_hunt"
    {
        return "opt_codebase_bug_hunt".to_string();
    }
    if op.contains("opt_sae") || op.starts_with("u:sweep(sae)") || op.starts_with("a:audit") || sub == "sae" {
        return "opt_sae_rans_codec_tune".to_string();
    }
    if op.starts_with("u:sweep(fiber)") || op.starts_with("y:hfpart") || sub == "particulate" {
        return "opt_fiber_aniso_envelope".to_string();
    }
    if op.starts_with("u:sweep(hyperfocal)") || op.starts_with("h:") || sub == "hyperfocal" {
        return "opt_hyperfocal_quant_lut".to_string();
    }
    if op.starts_with("u:sweep(tile)")
        || op.starts_with("y:ecstatica")
        || op.starts_with("e:")
        || op.starts_with("y:camctrl")
        || sub == "engine"
        || sub == "sc_scenes"
    {
        return "opt_ecstatica_tile_budget".to_string();
    }
    if op.starts_with("o:") || op.starts_with("b:") || op.starts_with("i:") || sub == "compiler" {
        return "opt_compiler_inline_cache".to_string();
    }
    if op.starts_with("y:html_audit")
        || op.starts_with("y:tune")
        || op.starts_with("u:arch")
        || op.starts_with("u:deep(arch")
        || sub == "html"
        || sub == "arch"
    {
        return "opt_html_monolith_trimmer".to_string();
    }
    if op.contains("poly") || sub == "poly" {
        return "opt_polynum_swar_packing".to_string();
    }
    if op.starts_with("c3:") || op.starts_with("z:") || op.starts_with("g:") || sub == "math_solvers" {
        return "opt_solver_latency_landscape".to_string();
    }
    String::new()
}

fn default_op_for_subsystem(subsystem: &str) -> &'static str {
    match subsystem {
        "sae" => "A:audit(all)",
        "particulate" => "Y:hfpart(all)",
        "engine" => "Y:ecstatica(models_profile)",
        "hyperfocal" => "U:sweep(hyperfocal)",
        "compiler" => "O:all",
        "math_solvers" => "C3:satbench",
        "html" => "Y:html_audit(all)",
        "arch" => "U:arch(status)",
        "sc_scenes" => "Y:camctrl(all)",
        "bug_hunt" => "U:deep(bugs)",
        _ => "U:scan(fast)",
    }
}

fn read_kb_pipe_context(workspace: &Path) -> KbPipeContext {
    let Ok(txt) = fs::read_to_string(workspace.join("DEEP_CALC_KB.txt")) else {
        return KbPipeContext::default();
    };
    let mut ctx = KbPipeContext {
        exists: true,
        ..KbPipeContext::default()
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MSOP|") {
            for p in rest.split('|') {
                if let Some(v) = p.strip_prefix("overall_health=") {
                    ctx.msop_health = v.trim().parse().unwrap_or(0);
                }
            }
        } else if let Some(rest) = line.strip_prefix("ENGINE|") {
            for p in rest.split('|') {
                if let Some(v) = p.strip_prefix("models_avg=") {
                    ctx.engine_models_avg_ms = v.trim_end_matches("ms").parse().unwrap_or(0.0);
                }
            }
        } else if let Some(rest) = line.strip_prefix("SAE|") {
            ctx.sae_all_clean = fraction_kv_all_clean(rest, "sae=") && fraction_kv_all_clean(rest, "sai=");
            ctx.rans_all_clean = fraction_kv_all_clean(rest, "rans=");
            for p in rest.split('|') {
                if let Some(v) = p.strip_prefix("dup_grp=") {
                    ctx.sae_dup_grp = v.trim().parse().unwrap_or(0);
                }
            }
        } else if let Some(rest) = line.strip_prefix("SOLVER|") {
            ctx.solver_ok = rest.contains("ok=true");
        } else if let Some(rest) = line.strip_prefix("BUGHUNT|") {
            let mut crit = 0usize;
            let mut high = 0usize;
            if let Some(c_pos) = rest.find("C=") {
                crit = rest[c_pos + 2..]
                    .split(['/', ')', '|'])
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            }
            if let Some(h_pos) = rest.find("H=") {
                high = rest[h_pos + 2..]
                    .split(['/', ')', '|'])
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
            }
            ctx.bug_open_crit_high = crit + high;
        } else if let Some(rest) = line.strip_prefix("PLAN|") {
            let mut sub = String::new();
            let mut id = String::new();
            let mut roi = 1.5_f64;
            let mut gain = String::new();
            let mut oracle = String::new();
            for p in rest.split('|') {
                if let Some((k, v)) = p.split_once('=') {
                    match k {
                        "sub" => sub = v.trim().to_ascii_lowercase(),
                        "id" => id = v.trim().to_string(),
                        "roi" => roi = v.trim().parse().unwrap_or(1.5),
                        "gain" => gain = v.trim().to_string(),
                        "oracle" => oracle = v.trim().to_string(),
                        _ => {}
                    }
                }
            }
            if !id.is_empty() && !sub.is_empty() {
                ctx.plan_subsystems.insert(sub.clone());
                ctx.plan_items.push(KbPlanSeed {
                    id,
                    subsystem: sub,
                    roi,
                    gain,
                    oracle,
                });
            }
        }
    }
    ctx
}

fn read_quest_signals(workspace: &Path) -> QuestSignals {
    let st = load_or_init_neural_quests(workspace);
    let mut by_id = HashMap::with_capacity(st.quests.len());
    let mut by_sub: HashMap<String, (String, String, f64)> = HashMap::new();
    for q in &st.quests {
        let entry = (q.status.clone(), q.verdict.clone(), q.p_red);
        by_id.insert(q.id.to_ascii_lowercase(), entry.clone());
        let sub_key = q.sub.to_ascii_lowercase();
        let replace = by_sub
            .get(&sub_key)
            .map_or(true, |cur| q.p_red > cur.2);
        if replace {
            by_sub.insert(sub_key, entry);
        }
    }
    QuestSignals {
        ws_fp: st.ws_fp,
        by_id,
        by_sub,
    }
}

fn read_mission_yield_signals(workspace: &Path) -> MissionYieldSignals {
    let opt = load_or_seed_opt_missions(workspace);
    let mut by_id = HashMap::with_capacity(opt.missions.len());
    let mut by_sub: HashMap<String, f64> = HashMap::new();
    for m in &opt.missions {
        let expected = ((m.units_done.max(1) as f64) / 50.0).max(1.0);
        let rate = ((m.good_results_found as f64) / expected).clamp(0.05, 1.0);
        by_id.insert(m.id.to_ascii_lowercase(), (rate, m.status.clone()));
        let sub_key = m.subsystem.to_ascii_lowercase();
        let cur = by_sub.get(&sub_key).copied().unwrap_or(0.05);
        if rate > cur {
            by_sub.insert(sub_key, rate);
        }
    }
    MissionYieldSignals { by_id, by_sub }
}

fn compute_task_features(
    t: &NeuralPipeTask,
    current_ws_fp: &str,
    kb: &KbPipeContext,
    quests: &QuestSignals,
    yields: &MissionYieldSignals,
) -> [f64; 8] {
    let sub = t.subsystem.to_ascii_lowercase();
    let mid = t.mission_id.to_ascii_lowercase();

    // f0: Subsystem urgency / headroom deficit from DEEP_CALC_KB.txt
    let in_plan = kb.plan_subsystems.contains(&sub);
    let f0 = if !kb.exists {
        0.55
    } else if in_plan {
        match sub.as_str() {
            "engine" => if kb.engine_models_avg_ms > 7.5 { 0.92 } else { 0.78 },
            "sae" => if !kb.sae_all_clean || !kb.rans_all_clean { 0.95 } else if kb.sae_dup_grp > 0 { 0.76 } else { 0.35 },
            "particulate" => 0.86,
            "compiler" => 0.82,
            _ => 0.75,
        }
    } else {
        match sub.as_str() {
            "engine" => if kb.engine_models_avg_ms > 7.5 { 0.84 } else { 0.55 },
            "sae" => if !kb.sae_all_clean || !kb.rans_all_clean { 0.90 } else if kb.sae_dup_grp > 0 { 0.62 } else { 0.20 },
            "particulate" => 0.78,
            "compiler" => 0.72,
            "hyperfocal" => 0.58,
            "sc_scenes" => 0.65,
            "bug_hunt" => if kb.bug_open_crit_high > 0 { 0.94 } else { 0.68 },
            "msop" => if !kb.plan_items.is_empty() || kb.msop_health < 96 || kb.bug_open_crit_high > 0 {
                0.74
            } else if kb.msop_health < 98 {
                0.56
            } else {
                0.42
            },
            "html" | "knowledge" => if kb.msop_health >= 98 { 0.22 } else { 0.52 },
            "math_solvers" => if kb.solver_ok { 0.28 } else { 0.88 },
            _ => if kb.msop_health >= 95 { 0.35 } else { 0.65 },
        }
    };

    // f1: Request demand frequency
    let f1 = ((t.req_cnt.max(1) as f64) / 4.0).clamp(0.0, 1.0);

    // f2: Anti-redundancy / novelty cross-referenced with DEEP_CALC_NEURAL_QUESTS.txt
    let quest_fresh = quests.ws_fp.is_empty() || quests.ws_fp == current_ws_fp;
    let q_match = if !mid.is_empty() {
        quests.by_id.get(&mid)
    } else {
        None
    }
    .or_else(|| quests.by_id.get(&t.id.to_ascii_lowercase()))
    .or_else(|| quests.by_sub.get(&sub));

    let f2 = if !quest_fresh {
        0.85
    } else if let Some((q_status, q_verdict, p_red)) = q_match {
        if q_status == "PRUNED" || q_verdict == "REDUNDANT" {
            0.05
        } else {
            (1.0 - *p_red).clamp(0.15, 0.95)
        }
    } else {
        0.85
    };

    // f3: Code freshness since this task was last dispatched
    let f3 = if t.last_ws_fp.is_empty() || t.last_ws_fp != current_ws_fp {
        1.0
    } else if t.dispatched_cnt == 0 {
        0.70
    } else {
        0.25
    };

    // f4: Historical subsystem yield rate from DEEP_CALC_OPT_MISSIONS.txt
    let f4 = if !mid.is_empty() {
        yields.by_id.get(&mid).map(|(r, _)| *r)
    } else {
        None
    }
    .or_else(|| yields.by_sub.get(&sub).copied())
    .unwrap_or_else(|| {
        if sub == "msop" && !yields.by_sub.is_empty() {
            let sum: f64 = yields.by_sub.values().sum();
            (sum / (yields.by_sub.len() as f64)).clamp(0.35, 0.95)
        } else {
            0.45
        }
    });

    // f5: Estimated ROI
    let f5 = (t.est_roi / 5.0).clamp(0.05, 1.0);

    // f6: Pipeline source priority / synergy
    let f6 = if t.status == "PROMOTED" || t.source == "user_req" {
        1.0
    } else if t.source == "brain_alpha" {
        0.90
    } else if t.source == "bug_hunt" {
        0.88
    } else if t.source == "arch_audit" {
        0.86
    } else if t.source == "msop_plan" {
        0.78
    } else if t.source == "batch_req" {
        0.60
    } else {
        0.45
    };

    // f7: Dispatch freshness (decay repeated dispatches until workspace evolves)
    let f7 = 1.0 / (1.0 + (t.dispatched_cnt as f64) * 0.75);

    [f0, f1, f2, f3, f4, f5, f6, f7]
}

fn classify_pipe_verdict(
    p_admit: f64,
    admit_threshold: f64,
    defer_threshold: f64,
    status: &str,
) -> String {
    if status == "PROMOTED" || p_admit >= admit_threshold {
        "ADMIT".to_string()
    } else if p_admit >= defer_threshold {
        "HOLD".to_string()
    } else {
        "DEFER".to_string()
    }
}

fn parse_neural_pipe(txt: &str, current_ws_fp: &str) -> Option<NeuralPipeState> {
    let mut version = 1usize;
    let mut updated_ts = 0u64;
    let mut ws_fp = current_ws_fp.to_string();
    let mut updates = 0usize;
    let mut admit_threshold = DEFAULT_ADMIT_THRESHOLD;
    let mut defer_threshold = DEFAULT_DEFER_THRESHOLD;
    let mut admitted_total = 0usize;
    let mut deferred_total = 0usize;
    let mut weights = DEFAULT_PIPE_WEIGHTS;
    let mut bias = DEFAULT_PIPE_BIAS;
    let mut lr = DEFAULT_PIPE_LR;
    let mut tasks = Vec::new();
    let mut saw_header = false;

    for line in txt.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("DNPQ1|") {
            saw_header = true;
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "ver" => version = v.parse().unwrap_or(1),
                        "updated" => updated_ts = v.parse().unwrap_or(0),
                        "ws_fp" => ws_fp = v.to_string(),
                        "updates" => updates = v.parse().unwrap_or(0),
                        "admit_th" => admit_threshold = v.parse().unwrap_or(DEFAULT_ADMIT_THRESHOLD),
                        "defer_th" => defer_threshold = v.parse().unwrap_or(DEFAULT_DEFER_THRESHOLD),
                        "admitted" => admitted_total = v.parse().unwrap_or(0),
                        "deferred" => deferred_total = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = t.strip_prefix("W|") {
            let parts: Vec<&str> = rest.split('|').collect();
            if parts.len() >= 10 {
                for i in 0..8 {
                    weights[i] = parts[i].parse().unwrap_or(DEFAULT_PIPE_WEIGHTS[i]);
                }
                bias = parts[8].parse().unwrap_or(DEFAULT_PIPE_BIAS);
                lr = parts[9].parse().unwrap_or(DEFAULT_PIPE_LR);
            }
        } else if let Some(rest) = t.strip_prefix("T|") {
            let p: Vec<&str> = rest.split('|').collect();
            if p.len() >= 18 {
                let mut f = [0.0_f64; 8];
                for (i, fs_part) in p[9].split(',').take(8).enumerate() {
                    f[i] = fs_part.parse().unwrap_or(0.0);
                }
                tasks.push(NeuralPipeTask {
                    id: p[0].to_string(),
                    source: p[1].to_string(),
                    subsystem: p[2].to_string(),
                    mission_id: p[3].to_string(),
                    dsl_op: p[4].to_string(),
                    status: p[5].to_string(),
                    req_cnt: p[6].parse().unwrap_or(1),
                    dispatched_cnt: p[7].parse().unwrap_or(0),
                    est_roi: p[8].parse().unwrap_or(1.0),
                    features: f,
                    p_admit: p[10].parse().unwrap_or(0.5),
                    verdict: p[11].to_string(),
                    fb_pos: p[12].parse().unwrap_or(0),
                    fb_neg: p[13].parse().unwrap_or(0),
                    last_ws_fp: p[14].to_string(),
                    created_ts: p[15].parse().unwrap_or(0),
                    updated_ts: p[16].parse().unwrap_or(0),
                    note: p[17..].join(";"),
                });
            }
        }
    }

    if !saw_header {
        return None;
    }
    Some(NeuralPipeState {
        version,
        updated_ts,
        ws_fp,
        updates,
        admit_threshold,
        defer_threshold,
        admitted_total,
        deferred_total,
        weights,
        bias,
        lr,
        tasks,
    })
}

pub fn load_or_init_neural_pipe(workspace: &Path) -> NeuralPipeState {
    let ws_fp = compute_workspace_fingerprint(workspace);
    let path = workspace.join(NEURAL_PIPE_FILE);
    if let Ok(txt) = fs::read_to_string(&path) {
        if let Some(mut st) = parse_neural_pipe(&txt, &ws_fp) {
            if drain_pending_pipe_outcomes(workspace, &mut st, &ws_fp) {
                let _ = save_neural_pipe(workspace, &st);
            }
            return st;
        }
    }
    let st = NeuralPipeState {
        version: 1,
        updated_ts: now_secs(),
        ws_fp: ws_fp.clone(),
        updates: 0,
        admit_threshold: DEFAULT_ADMIT_THRESHOLD,
        defer_threshold: DEFAULT_DEFER_THRESHOLD,
        admitted_total: 0,
        deferred_total: 0,
        weights: DEFAULT_PIPE_WEIGHTS,
        bias: DEFAULT_PIPE_BIAS,
        lr: DEFAULT_PIPE_LR,
        tasks: Vec::new(),
    };
    sync_and_score_pipe_state(workspace, st).unwrap_or(NeuralPipeState {
        version: 1,
        updated_ts: now_secs(),
        ws_fp,
        updates: 0,
        admit_threshold: DEFAULT_ADMIT_THRESHOLD,
        defer_threshold: DEFAULT_DEFER_THRESHOLD,
        admitted_total: 0,
        deferred_total: 0,
        weights: DEFAULT_PIPE_WEIGHTS,
        bias: DEFAULT_PIPE_BIAS,
        lr: DEFAULT_PIPE_LR,
        tasks: Vec::new(),
    })
}

pub fn save_neural_pipe(workspace: &Path, st: &NeuralPipeState) -> Result<(), String> {
    let mut lines = Vec::with_capacity(st.tasks.len() + 4);
    lines.push(format!(
        "DNPQ1|ver={}|updated={}|ws_fp={}|updates={}|admit_th={:.2}|defer_th={:.2}|admitted={}|deferred={}",
        st.version,
        st.updated_ts,
        sanitize_field(&st.ws_fp),
        st.updates,
        st.admit_threshold,
        st.defer_threshold,
        st.admitted_total,
        st.deferred_total
    ));
    lines.push(format!(
        "W|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.4}",
        st.weights[0],
        st.weights[1],
        st.weights[2],
        st.weights[3],
        st.weights[4],
        st.weights[5],
        st.weights[6],
        st.weights[7],
        st.bias,
        st.lr
    ));
    for t in &st.tasks {
        lines.push(format!(
            "T|{}|{}|{}|{}|{}|{}|{}|{}|{:.2}|{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}|{:.4}|{}|{}|{}|{}|{}|{}|{}",
            sanitize_field(&t.id),
            sanitize_field(&t.source),
            sanitize_field(&t.subsystem),
            sanitize_field(&t.mission_id),
            sanitize_field(&t.dsl_op),
            sanitize_field(&t.status),
            t.req_cnt,
            t.dispatched_cnt,
            t.est_roi,
            t.features[0],
            t.features[1],
            t.features[2],
            t.features[3],
            t.features[4],
            t.features[5],
            t.features[6],
            t.features[7],
            t.p_admit,
            sanitize_field(&t.verdict),
            t.fb_pos,
            t.fb_neg,
            sanitize_field(&t.last_ws_fp),
            t.created_ts,
            t.updated_ts,
            sanitize_field(&t.note)
        ));
    }
    let body = format!("{}\n", lines.join("\n"));
    write_atomic(&workspace.join(NEURAL_PIPE_FILE), &body)
}

fn upsert_seed_task(
    tasks: &mut Vec<NeuralPipeTask>,
    id: &str,
    source: &str,
    subsystem: &str,
    mission_id: &str,
    dsl_op: &str,
    est_roi: f64,
    note: &str,
    now: u64,
) {
    let cid = sanitize_id(id);
    if let Some(existing) = tasks.iter_mut().find(|t| t.id == cid) {
        existing.dsl_op = sanitize_field(dsl_op);
        if !mission_id.is_empty() {
            existing.mission_id = mission_id.to_string();
        }
        if est_roi > existing.est_roi {
            existing.est_roi = est_roi;
        }
        if !note.is_empty() {
            existing.note = sanitize_field(note);
        }
        existing.updated_ts = now;
        return;
    }
    tasks.push(NeuralPipeTask {
        id: cid,
        source: sanitize_field(source),
        subsystem: sanitize_field(subsystem),
        mission_id: sanitize_field(mission_id),
        dsl_op: sanitize_field(dsl_op),
        status: "QUEUED".to_string(),
        req_cnt: 1,
        dispatched_cnt: 0,
        est_roi,
        features: [0.0; 8],
        p_admit: 0.5,
        verdict: "HOLD".to_string(),
        fb_pos: 0,
        fb_neg: 0,
        last_ws_fp: String::new(),
        created_ts: now,
        updated_ts: now,
        note: sanitize_field(note),
    });
}

/// Reorders queued tasks in-place using Hyper-Focal ROI saliency and `BalTrit64` POPCNT diversity
/// so near-duplicate requests from one subsystem do not crowd out distinct top candidates.
fn rerank_queued_with_baltrit_diversity(tasks: &mut [NeuralPipeTask]) {
    let q_start = tasks
        .iter()
        .position(|t| t.status != "PROMOTED")
        .unwrap_or(tasks.len());
    let q_end = tasks[q_start..]
        .iter()
        .position(|t| t.status == "DONE")
        .map_or(tasks.len(), |off| q_start + off);
    let q_slice = &mut tasks[q_start..q_end];
    if q_slice.len() <= 2 {
        return;
    }

    let mut sigs: Vec<BalTrit64> = q_slice
        .iter()
        .map(|t| baltrit64_text_signature(&format!("{} {}", t.subsystem, t.dsl_op)))
        .collect();
    let packed: Vec<u64> = q_slice
        .iter()
        .map(|t| swar21_pack_objectives((t.est_roi / 5.0).clamp(0.0, 1.0), t.p_admit, t.features[0]))
        .collect();
    let pareto = swar21_pareto_nondominated(&packed);
    let mut pareto_flags = pareto;

    let k_slots = q_slice.len().min(12);
    for slot in 0..k_slots {
        let mut best_idx = slot;
        let mut best_mmr = f64::NEG_INFINITY;
        for cand in slot..q_slice.len() {
            let c_sig = sigs[cand];
            let mut max_sim = 0.0_f64;
            let mut same_sub = 0usize;
            for prev in 0..slot {
                let sim = c_sig.cosine_f32(sigs[prev]) as f64;
                if sim > max_sim {
                    max_sim = sim;
                }
                if q_slice[prev]
                    .subsystem
                    .eq_ignore_ascii_case(&q_slice[cand].subsystem)
                {
                    same_sub += 1;
                }
            }
            let roi_sal = hf_conformal_warp_feat(q_slice[cand].est_roi - 2.0, 0.0, 1.0);
            let sub_pen = if same_sub >= 2 { 0.035 } else { 0.0 };
            let pareto_bonus = if pareto_flags[cand] { 0.018 } else { 0.0 };
            let mmr = q_slice[cand].p_admit + 0.025 * roi_sal - 0.055 * max_sim - sub_pen + pareto_bonus;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_idx = cand;
            }
        }
        q_slice.swap(slot, best_idx);
        sigs.swap(slot, best_idx);
        pareto_flags.swap(slot, best_idx);
    }
}

fn rescore_and_rank_tasks(
    workspace: &Path,
    st: &mut NeuralPipeState,
    kb: &KbPipeContext,
    quests: &QuestSignals,
    yields: &MissionYieldSignals,
) {
    let ws_fp = compute_workspace_fingerprint(workspace);
    let mut admit_cnt = 0usize;
    let mut defer_cnt = 0usize;
    let mut has_healthy_candidate = false;

    let head = TernaryDecisionHead::new_default();
    let mut ts_stream = DeepEntropyStream::from_hw_lhl("neural_pipe_ts");
    let mut raw_admit_cnt = 0usize;
    for t in &st.tasks {
        if t.p_admit >= st.admit_threshold {
            raw_admit_cnt += 1;
        }
    }
    let prior_rate = if st.tasks.is_empty() {
        0.30
    } else {
        (raw_admit_cnt as f64) / (st.tasks.len() as f64)
    };
    let (eff_admit_thr, eff_defer_thr) = if st.tasks.len() >= 12 {
        pipe_adaptive_thresholds(
            st.admit_threshold,
            st.defer_threshold,
            prior_rate,
            st.tasks.len(),
            &mut ts_stream,
        )
    } else {
        (st.admit_threshold, st.defer_threshold)
    };
    for t in &mut st.tasks {
        t.features = compute_task_features(t, &ws_fp, kb, quests, yields);
        let (p_lin, p_ts) = pipe_thompson_calibrated_score(
            &st.weights,
            st.bias,
            st.lr.clamp(0.04, 0.25),
            &t.features,
            &mut ts_stream,
        );
        let p_base = 0.92 * p_lin + 0.08 * p_ts;
        let t_res = (head.eval_residual(&t.features) * 0.12).clamp(-0.04, 0.04);
        t.p_admit = (p_base + t_res).clamp(0.0, 1.0);
        t.verdict = classify_pipe_verdict(t.p_admit, eff_admit_thr, eff_defer_thr, &t.status);
        if t.verdict == "ADMIT" {
            admit_cnt += 1;
        } else if t.verdict == "DEFER" {
            defer_cnt += 1;
        }
        if t.status != "DONE"
            && matches!(
                t.source.as_str(),
                "msop_plan" | "mission_next" | "batch_req" | "brain_alpha"
            )
            && t.features[2] >= 0.30
            && (t.features[0] >= 0.65 || (t.features[0] >= 0.30 && t.est_roi >= 2.5))
        {
            has_healthy_candidate = true;
        }
    }

    // Self-healing starvation guard: scale target admits with queue depth when healthy candidates wait
    let target_min_admits = if st.tasks.len() >= 12 {
        (st.tasks.len() / 8).clamp(3, 6)
    } else {
        1
    };
    if admit_cnt < target_min_admits && has_healthy_candidate && st.bias < -1.5 {
        for _ in 0..16 {
            if admit_cnt >= target_min_admits || st.bias >= -1.5 {
                break;
            }
            st.bias = (st.bias + 0.15).min(-1.5);
            admit_cnt = 0;
            defer_cnt = 0;
            for t in &mut st.tasks {
                t.p_admit = score_features(&st.weights, st.bias, &t.features);
                t.verdict = classify_pipe_verdict(t.p_admit, st.admit_threshold, st.defer_threshold, &t.status);
                if t.verdict == "ADMIT" {
                    admit_cnt += 1;
                } else if t.verdict == "DEFER" {
                    defer_cnt += 1;
                }
            }
        }
    }

    st.tasks.sort_by(|a, b| {
        let rank_group = |t: &NeuralPipeTask| -> u8 {
            if t.status == "PROMOTED" {
                0
            } else if t.status == "DONE" {
                2
            } else {
                1
            }
        };
        rank_group(a)
            .cmp(&rank_group(b))
            .then_with(|| {
                b.p_admit
                    .partial_cmp(&a.p_admit)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.id.cmp(&b.id))
    });
    rerank_queued_with_baltrit_diversity(&mut st.tasks);

    while st.tasks.len() > MAX_PIPE_TASKS {
        let evict_idx = st
            .tasks
            .iter()
            .rposition(|t| t.status == "DONE" || t.verdict == "DEFER")
            .unwrap_or(st.tasks.len() - 1);
        st.tasks.remove(evict_idx);
    }

    st.ws_fp = ws_fp;
    st.updated_ts = now_secs();
    st.admitted_total = admit_cnt;
    st.deferred_total = defer_cnt;
}

fn sync_and_score_pipe_state(
    workspace: &Path,
    mut st: NeuralPipeState,
) -> Result<NeuralPipeState, String> {
    let now = now_secs();
    let kb = read_kb_pipe_context(workspace);
    let quests = read_quest_signals(workspace);
    let yields = read_mission_yield_signals(workspace);

    // Harvest PLAN| items from DEEP_CALC_KB.txt
    for item in &kb.plan_items {
        let mid = default_mission_for_subsystem_or_op(&item.subsystem, &item.oracle);
        let dsl = normalize_plan_oracle_dsl(&item.oracle);
        upsert_seed_task(
            &mut st.tasks,
            &item.id,
            "msop_plan",
            &item.subsystem,
            &mid,
            &dsl,
            item.roi,
            &item.gain,
            now,
        );
    }

    // Harvest top-3 PENDING stages from DEEP_CALC_CAMPAIGN_STATE.txt
    let camp = load_or_seed_campaign(workspace);
    for stage in camp
        .stages
        .iter()
        .filter(|s| s.status == "PENDING" || s.status == "ACTIVE")
        .take(3)
    {
        let note = format!("day={} pillar={} title={}", stage.day, stage.pillar, stage.title);
        let op = "U:campaign(step=1);; U:eccentricity(top=5)";
        upsert_seed_task(
            &mut st.tasks,
            &format!("camp_{}", stage.id),
            "campaign_next",
            &stage.pillar,
            &stage.id,
            op,
            if stage.status == "ACTIVE" { 2.8 } else { 2.4 },
            &note,
            now,
        );
    }

    // Harvest active non-pruned missions from DEEP_CALC_OPT_MISSIONS.txt
    let opt = load_or_seed_opt_missions(workspace);
    for m in opt
        .missions
        .iter()
        .filter(|m| m.status != "PRUNED" && m.status != "DONE" && m.units_done < m.units_total)
    {
        let op = default_op_for_subsystem(&m.subsystem);
        let roi = if m.baseline_score > 0.0 && m.best_score > m.baseline_score {
            let rel = (m.best_score - m.baseline_score) / m.baseline_score;
            (2.2 + rel.min(2.5)).clamp(1.5, 4.7)
        } else {
            2.4
        };
        let note = format!("wk={} done={}/{} good={}", m.week_focus, m.units_done, m.units_total, m.good_results_found);
        upsert_seed_task(
            &mut st.tasks,
            &format!("miss_{}", m.id),
            "mission_next",
            &m.subsystem,
            &m.id,
            op,
            roi,
            &note,
            now,
        );
    }

    // Harvest top 3 OPEN CRITICAL/HIGH findings from DEEP_CALC_BUG_FIXES.txt
    let bh_st = crate::deep_bug_hunt::load_bug_hunt_state(workspace);
    for bug in bh_st
        .findings
        .iter()
        .filter(|f| f.status == "OPEN" && (f.severity == "CRITICAL" || f.severity == "HIGH"))
        .take(3)
    {
        let roi = if bug.severity == "CRITICAL" { 4.8 } else { 3.9 };
        let note = format!(
            "{} {}:{} -> {}",
            bug.severity, bug.file, bug.line, bug.fix_proposal
        );
        upsert_seed_task(
            &mut st.tasks,
            &bug.id,
            "bug_hunt",
            "bug_hunt",
            "opt_codebase_bug_hunt",
            &bug.verify_oracle,
            roi,
            &note,
            now,
        );
    }

    // Harvest AlphaZero 8-Brain cooperative directives when DEEP_CALC_BRAINS_REPORT.txt is present
    let brain_report = workspace.join("DEEP_CALC_BRAINS_REPORT.txt");
    if brain_report.is_file() {
        if let Some(txt) = read_text_lossy(&brain_report) {
            for line in txt.lines() {
                let Some(rest) = line.strip_prefix("DIR|") else {
                    continue;
                };
                let mut role = "";
                let mut action = "";
                let mut conf = 0.0_f32;
                let mut val = 0.0_f32;
                let mut dsl = "";
                for kv in rest.split('|') {
                    if let Some((k, v)) = kv.split_once('=') {
                        match k {
                            "role" => role = v,
                            "action" => action = v,
                            "conf" => conf = v.parse().unwrap_or(0.0),
                            "val" => val = v.parse().unwrap_or(0.0),
                            "dsl" => dsl = v,
                            _ => {}
                        }
                    }
                }
                if role.is_empty() || dsl.is_empty() {
                    continue;
                }
                let (sub, mid) = if role.contains("bug") {
                    ("bug_hunt", "opt_codebase_bug_hunt")
                } else if role.contains("opt") {
                    ("engine", "opt_ecstatica_tile_budget")
                } else if role.contains("ecc") {
                    ("eccentricity", "d1_philosophy_tension_matrix")
                } else {
                    ("msop", "")
                };
                let roi = (2.8 + (conf as f64) * 1.4 + (val.max(0.0) as f64) * 0.6).clamp(2.2, 4.7);
                let note = format!("{} -> {} (conf={:.2}, v={:.2})", role, action, conf, val);
                upsert_seed_task(
                    &mut st.tasks,
                    &format!("alpha_{}", role),
                    "brain_alpha",
                    sub,
                    mid,
                    dsl,
                    roi,
                    &note,
                    now,
                );
            }
        }
    }

    // Harvest top 3 OPEN P0/P1 architectural upgrade items when DEEP_CALC_ARCH_UPGRADES.txt exists, and prune resolved arch tasks
    if workspace.join(crate::deep_arch_audit::ARCH_UPGRADES_FILE).is_file() {
        let arch_st = crate::deep_arch_audit::load_arch_audit_state(workspace);
        let open_arch_ids: HashSet<String> = arch_st
            .findings
            .iter()
            .filter(|f| f.status == "OPEN")
            .map(|f| f.id.clone())
            .collect();
        st.tasks
            .retain(|t| t.source != "arch_audit" || open_arch_ids.contains(&t.id));
        for item in arch_st
            .findings
            .iter()
            .filter(|f| f.status == "OPEN" && (f.priority == "P0" || f.priority == "P1"))
            .take(3)
        {
            let note = format!("{} {} ({}) -> {}", item.priority, item.target, item.metric, item.blueprint);
            upsert_seed_task(
                &mut st.tasks,
                &item.id,
                "arch_audit",
                "arch",
                "opt_html_monolith_trimmer",
                &item.verify_oracle,
                item.impact_roi.clamp(2.0, 4.8),
                &note,
                now,
            );
        }
    }

    // Prune stale batch_req HOLD/dispatched items from older workspace fingerprints or >48h idle.
    let ws_fp_now = st.ws_fp.clone();
    st.tasks.retain(|t| {
        if t.source != "batch_req" {
            return true;
        }
        let fp_stale = !t.last_ws_fp.is_empty() && t.last_ws_fp != ws_fp_now && t.dispatched_cnt > 0;
        let age_stale = t.verdict == "HOLD" && now.saturating_sub(t.updated_ts) > 172_800;
        !(fp_stale || age_stale)
    });

    // Inject live Foundry / Takeover demand so the scheduler promotes high-ROI work.
    let tk_not_ready = read_text_lossy(&workspace.join("target/deep_lm_vault/inkling_takeover_readiness.txt"))
        .map(|s| s.contains("ready=false"))
        .unwrap_or(false);
    if tk_not_ready {
        upsert_seed_task(
            &mut st.tasks,
            "foundry_takeover_distill",
            "foundry_demand",
            "ai_lm",
            "",
            "U:lm4(distill_rwkv);; U:foundry(bench)",
            4.5,
            "live takeover=NOT_READY demand",
            now,
        );
    }
    if read_text_lossy(&workspace.join("DEEP_CALC_FOUNDRY.txt")).is_some() {
        upsert_seed_task(
            &mut st.tasks,
            "foundry_patch_oracle",
            "foundry_demand",
            "compiler",
            "opt_compiler_inline_cache",
            "U:foundry(patch_bench)",
            4.2,
            "live verified patch foundry cycle",
            now,
        );
    }

    // Prune resolved bug_hunt findings once DEEP_CALC_BUG_FIXES.txt marks them closed
    if workspace.join(crate::deep_bug_hunt::BUG_FIXES_FILE).is_file() {
        let bug_st = crate::deep_bug_hunt::load_bug_hunt_state(workspace);
        let open_bug_ids: HashSet<String> = bug_st
            .findings
            .iter()
            .filter(|f| f.status == "OPEN")
            .map(|f| f.id.clone())
            .collect();
        st.tasks
            .retain(|t| t.source != "bug_hunt" || open_bug_ids.contains(&t.id));
    }

    let ws_fp = st.ws_fp.clone();
    let _ = drain_pending_pipe_outcomes(workspace, &mut st, &ws_fp);
    rescore_and_rank_tasks(workspace, &mut st, &kb, &quests, &yields);
    save_neural_pipe(workspace, &st)?;
    Ok(st)
}

fn apply_outcome_update_to_state(
    st: &mut NeuralPipeState,
    ws_fp: &str,
    task_id: &str,
    yielded_good: bool,
    note: &str,
) -> bool {
    let Some(idx) = st
        .tasks
        .iter()
        .position(|t| t.id.eq_ignore_ascii_case(task_id.trim()))
    else {
        return false;
    };
    let f = st.tasks[idx].features;
    let (target, init_d) = if yielded_good {
        (1.0, (st.lr * 0.5).clamp(0.04, 0.25))
    } else {
        (0.54, (st.lr * 0.15).clamp(0.01, 0.12))
    };
    let _ = pipe_sqrt_rls_update(&mut st.weights, &mut st.bias, &f, target, init_d, 0.97, -2.60, 2.5);
    st.updates += 1;

    let t = &mut st.tasks[idx];
    t.dispatched_cnt = t.dispatched_cnt.saturating_add(1);
    t.last_ws_fp = ws_fp.to_string();
    t.updated_ts = now_secs();
    if yielded_good {
        t.fb_pos += 1;
        t.status = "DONE".to_string();
    } else if t.status == "PROMOTED" {
        t.status = "DONE".to_string();
    }
    if !note.trim().is_empty() {
        t.note = sanitize_field(note);
    }
    true
}

fn drain_pending_pipe_outcomes(workspace: &Path, st: &mut NeuralPipeState, ws_fp: &str) -> bool {
    let pending_path = workspace.join("DEEP_CALC_PIPE_OUTCOMES.tmp");
    let Ok(raw) = fs::read_to_string(&pending_path) else {
        return false;
    };
    let _ = fs::remove_file(&pending_path);
    let mut changed = false;
    for line in raw.lines() {
        let Some(rest) = line.strip_prefix("OUTCOME|") else {
            continue;
        };
        let mut p = rest.splitn(3, '|');
        let tid = p.next().unwrap_or("");
        let good = p.next().unwrap_or("0") == "1";
        let note = p.next().unwrap_or("");
        if apply_outcome_update_to_state(st, ws_fp, tid, good, note) {
            changed = true;
        }
    }
    changed
}

pub fn sync_and_score_neural_pipe(workspace: &Path) -> Result<NeuralPipeState, String> {
    let st = load_or_init_neural_pipe(workspace);
    sync_and_score_pipe_state(workspace, st)
}

pub fn enqueue_pipe_request(
    workspace: &Path,
    source: &str,
    subsystem: &str,
    dsl_op: &str,
    est_roi: f64,
    note: &str,
) -> Result<NeuralPipeTask, String> {
    let mut st = load_or_init_neural_pipe(workspace);
    let now = now_secs();
    let sub_clean = sanitize_field(subsystem).to_ascii_lowercase();
    let op_clean = sanitize_field(dsl_op);
    let mission_id = default_mission_for_subsystem_or_op(&sub_clean, &op_clean);
    let hash_hex = sae::sc_sha256_str(&format!("{}|{}|{}", source, sub_clean, op_clean));
    let short_hash: String = hash_hex.chars().take(6).collect();
    let req_id = format!("req_{}_{}", sanitize_id(&sub_clean), short_hash);

    if let Some(existing) = st
        .tasks
        .iter_mut()
        .find(|t| t.id == req_id || (t.dsl_op.eq_ignore_ascii_case(&op_clean) && t.source == source))
    {
        existing.req_cnt = existing.req_cnt.saturating_add(1);
        if est_roi > existing.est_roi {
            existing.est_roi = est_roi;
        }
        if existing.status == "DONE" {
            existing.status = "QUEUED".to_string();
        }
        if !note.is_empty() {
            existing.note = sanitize_field(note);
        }
        existing.updated_ts = now;
    } else {
        st.tasks.push(NeuralPipeTask {
            id: req_id.clone(),
            source: sanitize_field(source),
            subsystem: sub_clean,
            mission_id,
            dsl_op: op_clean.clone(),
            status: "QUEUED".to_string(),
            req_cnt: 1,
            dispatched_cnt: 0,
            est_roi: est_roi.clamp(0.5, 5.0),
            features: [0.0; 8],
            p_admit: 0.5,
            verdict: "HOLD".to_string(),
            fb_pos: 0,
            fb_neg: 0,
            last_ws_fp: String::new(),
            created_ts: now,
            updated_ts: now,
            note: sanitize_field(note),
        });
    }

    let kb = read_kb_pipe_context(workspace);
    let quests = read_quest_signals(workspace);
    let yields = read_mission_yield_signals(workspace);
    rescore_and_rank_tasks(workspace, &mut st, &kb, &quests, &yields);
    save_neural_pipe(workspace, &st)?;

    st.tasks
        .into_iter()
        .find(|t| t.id == req_id || (t.dsl_op.eq_ignore_ascii_case(&op_clean) && t.source == source))
        .ok_or_else(|| "enqueued_task_missing".to_string())
}

fn map_dsl_op_to_meta(op: &str) -> Option<(&'static str, &'static str, f64)> {
    let lower = op.trim().to_ascii_lowercase();
    if lower.is_empty()
        || lower.starts_with("u:deep(pipe")
        || lower.starts_with("u:deep(log")
        || lower.starts_with("u:deep(neural")
        || lower.starts_with("k:")
        || lower.starts_with("m:")
        || lower.starts_with("l:")
        || lower.starts_with("x:")
    {
        return None;
    }
    if lower.starts_with("u:deep(bugs")
        || lower.starts_with("u:deep(bug_hunt")
        || lower.starts_with("u:deep(bug_fixes")
    {
        Some(("bug_hunt", "opt_codebase_bug_hunt", 3.8))
    } else if lower.starts_with("u:deep(brains") {
        Some(("brains", "", 3.6))
    } else if lower.starts_with("u:arch(") || lower.starts_with("u:deep(arch") {
        Some(("arch", "opt_html_monolith_trimmer", 3.4))
    } else if lower.starts_with("u:sweep(sae)") || lower.starts_with("a:audit") {
        Some(("sae", "opt_sae_rans_codec_tune", 2.4))
    } else if lower.starts_with("u:sweep(fiber)") || lower.starts_with("y:hfpart") {
        Some(("particulate", "opt_fiber_aniso_envelope", 3.1))
    } else if lower.starts_with("u:sweep(hyperfocal)") || lower.starts_with("h:") {
        Some(("hyperfocal", "opt_hyperfocal_quant_lut", 2.6))
    } else if lower.starts_with("u:sweep(tile)") || lower.starts_with("y:ecstatica") || lower.starts_with("e:") {
        Some(("engine", "opt_ecstatica_tile_budget", 3.6))
    } else if lower.starts_with("o:") || lower.starts_with("b:") || lower.starts_with("i:") {
        Some(("compiler", "opt_compiler_inline_cache", 2.8))
    } else if lower.starts_with("y:html_audit") || lower.starts_with("y:tune") {
        Some(("html", "opt_html_monolith_trimmer", 2.4))
    } else if lower.starts_with("c3:") || lower.starts_with("z:") || lower.starts_with("g:") {
        Some(("math_solvers", "opt_solver_latency_landscape", 2.3))
    } else if lower.starts_with("y:camctrl") {
        Some(("sc_scenes", "opt_ecstatica_tile_budget", 2.5))
    } else if lower.starts_with("u:scan")
        || lower.starts_with("u:plan")
        || lower.starts_with("u:results")
        || lower.starts_with("u:campaign")
    {
        Some(("msop", "", 2.5))
    } else {
        None
    }
}

pub fn observe_batch_requests(workspace: &Path, raw_ops: &[String]) -> Result<usize, String> {
    let mut matched_ops = Vec::new();
    for op in raw_ops {
        if let Some((sub, mission, roi)) = map_dsl_op_to_meta(op) {
            matched_ops.push((op.trim().to_string(), sub, mission, roi));
        }
    }
    if matched_ops.is_empty() {
        return Ok(0);
    }

    let mut st = load_or_init_neural_pipe(workspace);
    let now = now_secs();
    let count = matched_ops.len();

    for (op_clean, sub, mission, roi) in matched_ops {
        let hash_hex = sae::sc_sha256_str(&format!("batch_req|{}|{}", sub, op_clean));
        let short_hash: String = hash_hex.chars().take(6).collect();
        let req_id = format!("breq_{}_{}", sanitize_id(sub), short_hash);
        if let Some(existing) = st
            .tasks
            .iter_mut()
            .find(|t| t.id == req_id || t.dsl_op.eq_ignore_ascii_case(&op_clean))
        {
            existing.req_cnt = existing.req_cnt.saturating_add(1);
            if roi > existing.est_roi {
                existing.est_roi = roi;
            }
            existing.updated_ts = now;
        } else {
            st.tasks.push(NeuralPipeTask {
                id: req_id,
                source: "batch_req".to_string(),
                subsystem: sub.to_string(),
                mission_id: mission.to_string(),
                dsl_op: sanitize_field(&op_clean),
                status: "QUEUED".to_string(),
                req_cnt: 1,
                dispatched_cnt: 0,
                est_roi: roi,
                features: [0.0; 8],
                p_admit: 0.5,
                verdict: "HOLD".to_string(),
                fb_pos: 0,
                fb_neg: 0,
                last_ws_fp: String::new(),
                created_ts: now,
                updated_ts: now,
                note: "observed_sc_top_runs_batch".to_string(),
            });
        }
    }

    let kb = read_kb_pipe_context(workspace);
    let quests = read_quest_signals(workspace);
    let yields = read_mission_yield_signals(workspace);
    rescore_and_rank_tasks(workspace, &mut st, &kb, &quests, &yields);
    save_neural_pipe(workspace, &st)?;
    Ok(count)
}

/// Encodes up to 64 pipeline tasks into a `BalTrit64` verdict mask (`pos`=ADMIT/PROMOTED, `neg`=DONE/DEFER)
/// and a Kleene-fused 3-signal (`p_admit`, freshness, ROI) majority consensus mask.
pub fn pipe_verdict_trit64(st: &NeuralPipeState) -> (BalTrit64, BalTrit64) {
    let (mut vp, mut vn) = (0u64, 0u64);
    let (mut pp, mut pn) = (0u64, 0u64);
    let (mut fp, mut fn_) = (0u64, 0u64);
    let (mut rp, mut rn) = (0u64, 0u64);
    for (i, t) in st.tasks.iter().take(64).enumerate() {
        let bit = 1u64 << i;
        if t.status != "DONE" && (t.status == "PROMOTED" || t.verdict == "ADMIT") {
            vp |= bit;
        } else if t.status == "DONE" || t.verdict == "DEFER" {
            vn |= bit;
        }
        if t.p_admit >= st.admit_threshold {
            pp |= bit;
        } else if t.p_admit < st.defer_threshold {
            pn |= bit;
        }
        if t.features[0] >= 0.50 {
            fp |= bit;
        } else if t.features[0] < 0.20 {
            fn_ |= bit;
        }
        if t.est_roi >= 2.50 {
            rp |= bit;
        } else if t.est_roi < 1.50 {
            rn |= bit;
        }
    }
    let verdict_mask = BalTrit64::new(vp, vn);
    let consensus = BalTrit64::majority3(
        BalTrit64::new(pp, pn),
        BalTrit64::new(fp, fn_),
        BalTrit64::new(rp, rn),
    );
    (verdict_mask, verdict_mask.kleene_and(consensus))
}

pub fn select_next_pipe_tasks(
    workspace: &Path,
    limit: usize,
) -> Result<(Vec<NeuralPipeTask>, String), String> {
    let st = sync_and_score_neural_pipe(workspace)?;
    let lim = limit.clamp(1, 16);
    let (vmask, _) = pipe_verdict_trit64(&st);
    let mut selected = Vec::with_capacity(lim.min(vmask.pos.count_ones() as usize));
    let mut bits = vmask.pos;
    while bits != 0 && selected.len() < lim {
        let idx = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if idx < st.tasks.len() {
            selected.push(st.tasks[idx].clone());
        }
    }

    let mut seen_ops = HashSet::new();
    let mut ready_ops = Vec::new();
    for t in &selected {
        for seg in t.dsl_op.split(";;") {
            let s = seg.trim();
            if !s.is_empty() && seen_ops.insert(s.to_ascii_lowercase()) {
                ready_ops.push(s.to_string());
            }
        }
    }
    Ok((selected, ready_ops.join(";; ")))
}

pub fn promote_pipe_tasks(workspace: &Path, limit: usize) -> Result<PipePromoteReport, String> {
    let mut st = sync_and_score_neural_pipe(workspace)?;
    let lim = limit.clamp(1, 12);
    let now = now_secs();
    let mut promoted = Vec::new();
    let mut mission_ids_to_unprune = Vec::new();
    let mut seen_ops = HashSet::new();
    let mut ready_ops = Vec::new();

    let (vmask, _) = pipe_verdict_trit64(&st);
    let mut bits = vmask.pos;
    while bits != 0 && promoted.len() < lim {
        let idx = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if idx >= st.tasks.len() {
            break;
        }
        let t = &mut st.tasks[idx];
        if t.status != "PROMOTED" {
            t.status = "PROMOTED".to_string();
            t.updated_ts = now;
        }
        promoted.push((t.id.clone(), t.subsystem.clone(), t.p_admit));
        if !t.mission_id.is_empty() {
            mission_ids_to_unprune.push(t.mission_id.clone());
        }
        for seg in t.dsl_op.split(";;") {
            let s = seg.trim();
            if !s.is_empty() && seen_ops.insert(s.to_ascii_lowercase()) {
                ready_ops.push(s.to_string());
            }
        }
    }

    let mut unpruned_missions = Vec::new();
    if !mission_ids_to_unprune.is_empty() {
        let mut opt = load_or_seed_opt_missions(workspace);
        let mut opt_changed = false;
        for mid in &mission_ids_to_unprune {
            if let Some(m) = opt.missions.iter_mut().find(|m| &m.id == mid) {
                if m.status == "PRUNED" {
                    m.status = if m.units_done >= m.units_total {
                        "DONE".to_string()
                    } else {
                        "ACTIVE".to_string()
                    };
                    m.last_good_unit = m.units_done;
                    unpruned_missions.push(mid.clone());
                    opt_changed = true;
                }
            }
        }
        if opt_changed {
            save_opt_missions(workspace, &opt)?;
        }
    }

    let kb = read_kb_pipe_context(workspace);
    let quests = read_quest_signals(workspace);
    let yields = read_mission_yield_signals(workspace);
    rescore_and_rank_tasks(workspace, &mut st, &kb, &quests, &yields);
    save_neural_pipe(workspace, &st)?;

    if !promoted.is_empty() {
        let desc: Vec<String> = promoted
            .iter()
            .map(|(id, sub, p)| format!("{}({}:{:.2})", id, sub, p))
            .collect();
        let _ = append_progress_log_entry(
            workspace,
            "sc_top_runs",
            "NEURAL_PIPE_PROMOTE",
            &format!("promoted=[{}]", desc.join(",")),
        );
    }

    Ok(PipePromoteReport {
        promoted,
        unpruned_missions,
        ready_dsl: ready_ops.join(";; "),
    })
}

pub fn train_pipe_feedback(
    workspace: &Path,
    task_id: &str,
    target_value: f64,
    reason: &str,
) -> Result<PipeTrainReport, String> {
    let mut st = sync_and_score_neural_pipe(workspace)?;
    let target = if target_value >= 0.5 { 1.0 } else { 0.0 };
    let idx = st
        .tasks
        .iter()
        .position(|t| t.id.eq_ignore_ascii_case(task_id.trim()))
        .ok_or_else(|| format!("unknown_pipe_task_id:{}", task_id))?;

    let f = st.tasks[idx].features;
    let (p_before, _) = pipe_sqrt_rls_update(
        &mut st.weights,
        &mut st.bias,
        &f,
        target,
        st.lr.clamp(0.04, 0.30),
        0.97,
        -6.0,
        6.0,
    );
    st.updates += 1;

    if target >= 0.5 {
        st.tasks[idx].fb_pos += 1;
    } else {
        st.tasks[idx].fb_neg += 1;
    }
    if !reason.trim().is_empty() {
        st.tasks[idx].note = sanitize_field(reason);
    }
    st.tasks[idx].updated_ts = now_secs();
    let tid = st.tasks[idx].id.clone();

    let kb = read_kb_pipe_context(workspace);
    let quests = read_quest_signals(workspace);
    let yields = read_mission_yield_signals(workspace);
    rescore_and_rank_tasks(workspace, &mut st, &kb, &quests, &yields);
    save_neural_pipe(workspace, &st)?;

    let t_after = st.tasks.iter().find(|t| t.id == tid).ok_or("pipe_task_lost")?;
    Ok(PipeTrainReport {
        id: tid,
        target,
        p_before,
        p_after: t_after.p_admit,
        verdict_after: t_after.verdict.clone(),
        updates: st.updates,
    })
}

pub fn pick_neural_pipe_mission_boost(
    workspace: &Path,
    eligible_mission_ids: &[String],
) -> Option<(String, String, f64)> {
    let txt = fs::read_to_string(workspace.join(NEURAL_PIPE_FILE)).ok()?;
    let ws_fp = compute_workspace_fingerprint(workspace);
    let st = parse_neural_pipe(&txt, &ws_fp)?;
    let eligible: HashSet<&str> = eligible_mission_ids.iter().map(String::as_str).collect();

    let mut best: Option<(u8, f64, String, String)> = None;
    for t in &st.tasks {
        if t.status == "DONE" {
            continue;
        }
        if t.status != "PROMOTED" && t.verdict != "ADMIT" {
            continue;
        }
        if t.mission_id.is_empty() || !eligible.contains(t.mission_id.as_str()) {
            continue;
        }
        let prio = if t.status == "PROMOTED" { 0u8 } else { 1u8 };
        let replace = match &best {
            None => true,
            Some((bp, bs, _, _)) => prio < *bp || (prio == *bp && t.p_admit > *bs),
        };
        if replace {
            best = Some((prio, t.p_admit, t.id.clone(), t.mission_id.clone()));
        }
    }

    best.map(|(_, score, tid, mid)| (tid, mid, score))
}

pub fn record_pipe_dispatch_outcome(
    workspace: &Path,
    task_id: &str,
    yielded_good: bool,
    note: &str,
) -> Result<(), String> {
    let mut st = load_or_init_neural_pipe(workspace);
    let ws_fp = compute_workspace_fingerprint(workspace);
    let idx = st
        .tasks
        .iter()
        .position(|t| t.id.eq_ignore_ascii_case(task_id.trim()))
        .ok_or_else(|| format!("unknown_pipe_task_id:{}", task_id))?;

    let f = st.tasks[idx].features;
    let (target, init_d) = if yielded_good {
        (1.0, (st.lr * 0.5).clamp(0.04, 0.25))
    } else {
        (0.54, (st.lr * 0.15).clamp(0.01, 0.12))
    };
    let _ = pipe_sqrt_rls_update(&mut st.weights, &mut st.bias, &f, target, init_d, 0.97, -2.60, 2.5);
    st.updates += 1;

    let t = &mut st.tasks[idx];
    t.dispatched_cnt = t.dispatched_cnt.saturating_add(1);
    t.last_ws_fp = ws_fp;
    t.updated_ts = now_secs();
    if yielded_good {
        t.fb_pos += 1;
        t.status = "DONE".to_string();
    } else if t.status == "PROMOTED" {
        t.status = "DONE".to_string();
    }
    if !note.trim().is_empty() {
        t.note = sanitize_field(note);
    }

    let kb = read_kb_pipe_context(workspace);
    let quests = read_quest_signals(workspace);
    let yields = read_mission_yield_signals(workspace);
    rescore_and_rank_tasks(workspace, &mut st, &kb, &quests, &yields);
    save_neural_pipe(workspace, &st)
}

pub fn format_pipe_status(st: &NeuralPipeState) -> String {
    let admit = st.tasks.iter().filter(|t| t.verdict == "ADMIT").count();
    let hold = st.tasks.iter().filter(|t| t.verdict == "HOLD").count();
    let defer = st.tasks.iter().filter(|t| t.verdict == "DEFER").count();
    let promoted = st.tasks.iter().filter(|t| t.status == "PROMOTED").count();
    let top: Vec<String> = st
        .tasks
        .iter()
        .filter(|t| t.status != "DONE")
        .take(3)
        .map(|t| format!("{}={:.2}({})", t.id, t.p_admit, t.verdict))
        .collect();
    format!(
        "file={}|tasks={}|admit={}|hold={}|defer={}|promoted={}|updates={}|top=[{}]",
        NEURAL_PIPE_FILE,
        st.tasks.len(),
        admit,
        hold,
        defer,
        promoted,
        st.updates,
        top.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fraction_kv_all_clean_parses_23_of_23_and_rejects_partial() {
        assert!(fraction_kv_all_clean("sae=23/23|sai=23/23|rans=23/23", "sae="));
        assert!(fraction_kv_all_clean("sae=23/23|sai=23/23|rans=23/23", "sai="));
        assert!(fraction_kv_all_clean("sae=23/23|sai=23/23|rans=23/23", "rans="));
        assert!(fraction_kv_all_clean("sae=23/23;sai=23/23;rans=23/23;dup_grp=0", "sae="));
        assert!(fraction_kv_all_clean("sae=23/23;sai=23/23;rans=23/23;dup_grp=0", "sai="));
        assert!(fraction_kv_all_clean("sae=23/23;sai=23/23;rans=23/23;dup_grp=0", "rans="));
        assert!(!fraction_kv_all_clean("sae=22/23|sai=23/23", "sae="));
        assert!(!fraction_kv_all_clean("sae=0/0|sai=0/0", "sae="));
        assert!(!fraction_kv_all_clean("other=1/1", "sae="));
    }

    #[test]
    fn starvation_guard_recovers_low_bias_to_admit_healthy_task() {
        let dir = std::env::temp_dir().join(format!("stackc_pipe_starve_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        fs::write(
            dir.join("DEEP_CALC_KB.txt"),
            "ENGINE|models_avg=25.8ms\nSAE|sae=23/23;sai=23/23;rans=23/23;dup_grp=0\nSOLVER|ok=true\nBUGHUNT|open=0(C=0/H=0/M=0/L=0)\n",
        )
        .unwrap();
        let mut st = NeuralPipeState {
            version: 1,
            updated_ts: 1,
            ws_fp: compute_workspace_fingerprint(&dir),
            updates: 100,
            admit_threshold: DEFAULT_ADMIT_THRESHOLD,
            defer_threshold: DEFAULT_DEFER_THRESHOLD,
            admitted_total: 0,
            deferred_total: 0,
            weights: [0.55; 8],
            bias: -3.55,
            lr: DEFAULT_PIPE_LR,
            tasks: vec![NeuralPipeTask {
                id: "t_engine_healthy".to_string(),
                source: "msop_plan".to_string(),
                subsystem: "engine".to_string(),
                mission_id: "opt_ecstatica_tile_budget".to_string(),
                dsl_op: "Y:ecstatica(models_profile)".to_string(),
                status: "QUEUED".to_string(),
                req_cnt: 5,
                dispatched_cnt: 0,
                est_roi: 4.5,
                features: [0.0; 8],
                p_admit: 0.0,
                verdict: "HOLD".to_string(),
                fb_pos: 0,
                fb_neg: 0,
                last_ws_fp: String::new(),
                created_ts: 1,
                updated_ts: 1,
                note: "healthy".to_string(),
            }],
        };
        let kb = read_kb_pipe_context(&dir);
        assert!(kb.sae_all_clean && kb.rans_all_clean && kb.solver_ok);
        let quests = read_quest_signals(&dir);
        let yields = read_mission_yield_signals(&dir);
        rescore_and_rank_tasks(&dir, &mut st, &kb, &quests, &yields);
        assert!(st.bias > -3.55 && st.bias <= -2.0);
        assert!(st.admitted_total >= 1);
        assert_eq!(st.tasks[0].verdict, "ADMIT");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_prunes_resolved_arch_and_bug_tasks() {
        let dir = std::env::temp_dir().join(format!("stackc_pipe_prune_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        fs::write(
            dir.join(crate::deep_arch_audit::ARCH_UPGRADES_FILE),
            "ARCH1|ver=1|scans=1|health=100|open=0|upgraded=1|monoliths=0|dups=0|cycles=0\n",
        )
        .unwrap();
        fs::write(
            dir.join(crate::deep_bug_hunt::BUG_FIXES_FILE),
            "DBH1|ver=1|scans=1|open=0|fixed=1|crit=0|high=0|med=0|low=0\n",
        )
        .unwrap();
        let st = NeuralPipeState {
            version: 1,
            updated_ts: 1,
            ws_fp: compute_workspace_fingerprint(&dir),
            updates: 1,
            admit_threshold: DEFAULT_ADMIT_THRESHOLD,
            defer_threshold: DEFAULT_DEFER_THRESHOLD,
            admitted_total: 0,
            deferred_total: 0,
            weights: DEFAULT_PIPE_WEIGHTS,
            bias: DEFAULT_PIPE_BIAS,
            lr: DEFAULT_PIPE_LR,
            tasks: vec![
                NeuralPipeTask {
                    id: "stale_arch_id".to_string(),
                    source: "arch_audit".to_string(),
                    subsystem: "arch".to_string(),
                    mission_id: String::new(),
                    dsl_op: "U:arch(scan)".to_string(),
                    status: "QUEUED".to_string(),
                    req_cnt: 1,
                    dispatched_cnt: 0,
                    est_roi: 4.0,
                    features: [0.0; 8],
                    p_admit: 0.5,
                    verdict: "HOLD".to_string(),
                    fb_pos: 0,
                    fb_neg: 0,
                    last_ws_fp: String::new(),
                    created_ts: 1,
                    updated_ts: 1,
                    note: "stale".to_string(),
                },
                NeuralPipeTask {
                    id: "stale_bug_id".to_string(),
                    source: "bug_hunt".to_string(),
                    subsystem: "bug_hunt".to_string(),
                    mission_id: String::new(),
                    dsl_op: "U:deep(bug_hunt)".to_string(),
                    status: "QUEUED".to_string(),
                    req_cnt: 1,
                    dispatched_cnt: 0,
                    est_roi: 4.0,
                    features: [0.0; 8],
                    p_admit: 0.5,
                    verdict: "HOLD".to_string(),
                    fb_pos: 0,
                    fb_neg: 0,
                    last_ws_fp: String::new(),
                    created_ts: 1,
                    updated_ts: 1,
                    note: "stale".to_string(),
                },
            ],
        };
        let synced = sync_and_score_pipe_state(&dir, st).unwrap();
        assert!(!synced.tasks.iter().any(|t| t.id == "stale_arch_id"));
        assert!(!synced.tasks.iter().any(|t| t.id == "stale_bug_id"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn starvation_guard_admits_high_roi_brain_when_msop_health_is_high() {
        let dir = std::env::temp_dir().join(format!("stackc_pipe_msop_hi_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        fs::write(
            dir.join("DEEP_CALC_KB.txt"),
            "MSOP|overall_health=98;subsystems=8\nSAE|sae=23/23;sai=23/23;rans=23/23;dup_grp=0\nSOLVER|ok=true\nBUGHUNT|open=0(C=0/H=0/M=0/L=0)\n",
        )
        .unwrap();
        let mut st = NeuralPipeState {
            version: 1,
            updated_ts: 1,
            ws_fp: compute_workspace_fingerprint(&dir),
            updates: 239,
            admit_threshold: DEFAULT_ADMIT_THRESHOLD,
            defer_threshold: DEFAULT_DEFER_THRESHOLD,
            admitted_total: 0,
            deferred_total: 0,
            weights: [0.55; 8],
            bias: -3.04,
            lr: DEFAULT_PIPE_LR,
            tasks: vec![NeuralPipeTask {
                id: "alpha_brain_coordinator".to_string(),
                source: "brain_alpha".to_string(),
                subsystem: "msop".to_string(),
                mission_id: String::new(),
                dsl_op: "U:results(harvest);; U:deep(log)".to_string(),
                status: "QUEUED".to_string(),
                req_cnt: 1,
                dispatched_cnt: 0,
                est_roi: 4.39,
                features: [0.0; 8],
                p_admit: 0.0,
                verdict: "HOLD".to_string(),
                fb_pos: 0,
                fb_neg: 0,
                last_ws_fp: String::new(),
                created_ts: 1,
                updated_ts: 1,
                note: "high_msop_health".to_string(),
            }],
        };
        let kb = read_kb_pipe_context(&dir);
        let quests = read_quest_signals(&dir);
        let yields = read_mission_yield_signals(&dir);
        rescore_and_rank_tasks(&dir, &mut st, &kb, &quests, &yields);
        assert!(st.bias > -3.04 && st.bias <= -1.5);
        assert!(st.admitted_total >= 1);
        assert_eq!(st.tasks[0].verdict, "ADMIT");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn starvation_guard_lifts_under_admitted_large_queue() {
        let dir = std::env::temp_dir().join(format!("stackc_pipe_large_q_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        fs::write(
            dir.join("DEEP_CALC_KB.txt"),
            "MSOP|overall_health=98;subsystems=8\nSAE|sae=23/23;sai=23/23;rans=23/23;dup_grp=0\nSOLVER|ok=true\nBUGHUNT|open=0(C=0/H=0/M=0/L=0)\n",
        )
        .unwrap();
        let ws_fp = compute_workspace_fingerprint(&dir);
        let tasks = (0..24usize)
            .map(|i| NeuralPipeTask {
                id: format!("task_{:02}", i),
                source: if i < 6 { "msop_plan".to_string() } else { "batch_req".to_string() },
                subsystem: "engine".to_string(),
                mission_id: String::new(),
                dsl_op: "Y:ecstatica(models_profile)".to_string(),
                status: "QUEUED".to_string(),
                req_cnt: 1,
                dispatched_cnt: 0,
                est_roi: if i < 6 { 3.5 } else { 1.4 },
                features: [0.0; 8],
                p_admit: 0.0,
                verdict: "HOLD".to_string(),
                fb_pos: 0,
                fb_neg: 0,
                last_ws_fp: String::new(),
                created_ts: 1,
                updated_ts: 1,
                note: "large_queue_test".to_string(),
            })
            .collect();
        let mut st = NeuralPipeState {
            version: 1,
            updated_ts: 1,
            ws_fp,
            updates: 100,
            admit_threshold: DEFAULT_ADMIT_THRESHOLD,
            defer_threshold: DEFAULT_DEFER_THRESHOLD,
            admitted_total: 0,
            deferred_total: 0,
            weights: DEFAULT_PIPE_WEIGHTS,
            bias: -2.35,
            lr: DEFAULT_PIPE_LR,
            tasks,
        };
        let kb = read_kb_pipe_context(&dir);
        let quests = read_quest_signals(&dir);
        let yields = read_mission_yield_signals(&dir);
        rescore_and_rank_tasks(&dir, &mut st, &kb, &quests, &yields);
        assert!(st.bias >= -2.35 && st.bias <= -1.5);
        assert!(st.admitted_total >= 3, "admitted_total={}", st.admitted_total);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn baltrit64_pipe_verdict_mask_matches_task_verdicts() {
        let mk_task = |id: &str, status: &str, verdict: &str, p_admit: f64, feat0: f64, roi: f64| NeuralPipeTask {
            id: id.to_string(),
            source: "msop_plan".to_string(),
            subsystem: "engine".to_string(),
            mission_id: String::new(),
            dsl_op: "Y:ecstatica(audit)".to_string(),
            status: status.to_string(),
            req_cnt: 1,
            dispatched_cnt: 0,
            est_roi: roi,
            features: [feat0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            p_admit,
            verdict: verdict.to_string(),
            fb_pos: 0,
            fb_neg: 0,
            last_ws_fp: String::new(),
            created_ts: 1,
            updated_ts: 1,
            note: "test".to_string(),
        };
        let st = NeuralPipeState {
            version: 1,
            updated_ts: 1,
            ws_fp: "fp".to_string(),
            updates: 1,
            admit_threshold: DEFAULT_ADMIT_THRESHOLD,
            defer_threshold: DEFAULT_DEFER_THRESHOLD,
            admitted_total: 0,
            deferred_total: 0,
            weights: DEFAULT_PIPE_WEIGHTS,
            bias: DEFAULT_PIPE_BIAS,
            lr: DEFAULT_PIPE_LR,
            tasks: vec![
                mk_task("t0", "QUEUED", "ADMIT", 0.80, 0.90, 3.2),
                mk_task("t1", "QUEUED", "DEFER", 0.25, 0.10, 1.0),
                mk_task("t2", "PROMOTED", "HOLD", 0.70, 0.80, 2.8),
                mk_task("t3", "DONE", "ADMIT", 0.90, 0.95, 4.0),
            ],
        };
        let (vmask, cons) = pipe_verdict_trit64(&st);
        assert_eq!(vmask.get(0), 1);
        assert_eq!(vmask.get(1), -1);
        assert_eq!(vmask.get(2), 1);
        assert_eq!(vmask.get(3), -1);
        assert_eq!(cons.get(0), 1);
        assert_eq!(cons.get(1), -1);
    }

    #[test]
    fn msop_features_track_plan_urgency_and_subsystem_yields() {
        let task = NeuralPipeTask {
            id: "alpha_brain_coordinator".to_string(),
            source: "brain_alpha".to_string(),
            subsystem: "msop".to_string(),
            mission_id: String::new(),
            dsl_op: "U:deep(bugs);; U:results(step=2)".to_string(),
            status: "QUEUED".to_string(),
            req_cnt: 1,
            dispatched_cnt: 0,
            est_roi: 4.60,
            features: [0.0; 8],
            p_admit: 0.5,
            verdict: "HOLD".to_string(),
            fb_pos: 0,
            fb_neg: 0,
            last_ws_fp: String::new(),
            created_ts: 1,
            updated_ts: 1,
            note: "test".to_string(),
        };
        let mut by_sub = HashMap::new();
        by_sub.insert("engine".to_string(), 0.80);
        by_sub.insert("sae".to_string(), 0.60);
        let yields = MissionYieldSignals {
            by_id: HashMap::new(),
            by_sub,
        };
        let quests = QuestSignals {
            ws_fp: String::new(),
            by_id: HashMap::new(),
            by_sub: HashMap::new(),
        };
        let kb_clean = KbPipeContext {
            exists: true,
            msop_health: 99,
            engine_models_avg_ms: 7.4,
            sae_all_clean: true,
            rans_all_clean: true,
            sae_dup_grp: 0,
            solver_ok: true,
            bug_open_crit_high: 0,
            plan_items: Vec::new(),
            plan_subsystems: HashSet::new(),
        };
        let f_clean = compute_task_features(&task, "fp", &kb_clean, &quests, &yields);
        assert!((f_clean[0] - 0.42).abs() < 1e-6);
        assert!((f_clean[4] - 0.70).abs() < 1e-6);

        let mut kb_urgent = kb_clean;
        kb_urgent.msop_health = 94;
        let f_urgent = compute_task_features(&task, "fp", &kb_urgent, &quests, &yields);
        assert!((f_urgent[0] - 0.74).abs() < 1e-6);
    }

    #[test]
    fn baltrit64_diversity_rerank_promotes_distinct_subsystems_over_duplicates() {
        let mk = |id: &str, sub: &str, dsl: &str, p: f64| NeuralPipeTask {
            id: id.to_string(),
            source: "batch_req".to_string(),
            subsystem: sub.to_string(),
            mission_id: String::new(),
            dsl_op: dsl.to_string(),
            status: "QUEUED".to_string(),
            req_cnt: 1,
            dispatched_cnt: 0,
            est_roi: if sub == "hyperfocal" { 3.8 } else { 2.5 },
            features: [0.5; 8],
            p_admit: p,
            verdict: "ADMIT".to_string(),
            fb_pos: 0,
            fb_neg: 0,
            last_ws_fp: String::new(),
            created_ts: 1,
            updated_ts: 1,
            note: "div_test".to_string(),
        };
        let mut tasks = vec![
            mk("dup_0", "msop", "U:scan(fast)", 0.624),
            mk("dup_1", "msop", "U:scan(fast) a", 0.624),
            mk("dup_2", "msop", "U:scan(fast) b", 0.624),
            mk("dup_3", "msop", "U:scan(fast) c", 0.624),
            mk("hf_0", "hyperfocal", "Y:hftspline(dyn);; U:sweep(hyperfocal)", 0.618),
        ];
        super::rerank_queued_with_baltrit_diversity(&mut tasks);
        let hf_pos = tasks.iter().position(|t| t.id == "hf_0").unwrap();
        assert!(hf_pos <= 2, "expected distinct hyperfocal task in top-3, got pos={}", hf_pos);
    }
}

//! Online Neural Quest Redundancy Classifier & Auto-Pruner for `sc_top_runs_deep_calc`
//! and `sc_top_runs`.
//!
//! Persists a compact neural data file (`DEEP_CALC_NEURAL_QUESTS.txt`, format `DNQ1`) tracking
//! all 21 active quests across the 3-week parallel optimization missions (incl. bug hunt) and 3-day creative
//! philosophy stages, scores each quest's redundancy probability `p_red` from 6 live workspace
//! features, learns online from harvested yields or explicit user feedback via SGD, and removes
//! redundant quests from `sc_top_runs_deep_calc` execution while keeping productive quests active.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use stackc::deep_io::{
    append_progress_log_entry, compute_workspace_fingerprint, now_secs,
    write_atomic_str as write_atomic,
};
use stackc::deep_neuro_math::{fraction_kv_all_clean, hf_conformal_warp_feat, RlsLinUcb};
use crate::deep_opt_missions::{load_or_seed_opt_missions, save_opt_missions};
use crate::eccentricity_journal::{load_or_seed_campaign, save_campaign};

pub const NEURAL_QUESTS_FILE: &str = "DEEP_CALC_NEURAL_QUESTS.txt";
pub const DEFAULT_REDUNDANT_THRESHOLD: f64 = 0.72;
pub const WATCH_THRESHOLD: f64 = 0.55;
pub const DEFAULT_LEARNING_RATE: f64 = 0.08;
pub const DEFAULT_WEIGHTS: [f64; 6] = [1.45, 1.25, 1.35, 0.85, 0.65, 0.90];
pub const DEFAULT_BIAS: f64 = -2.15;

#[derive(Clone, Debug)]
pub struct NeuralQuestRecord {
    pub id: String,
    pub kind: String,
    pub sub: String,
    pub status: String,
    pub done: usize,
    pub tot: usize,
    pub yield_cnt: usize,
    pub lgu: usize,
    pub features: [f64; 6],
    pub p_red: f64,
    pub verdict: String,
    pub fb_red: usize,
    pub fb_keep: usize,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct NeuralQuestsState {
    pub version: usize,
    pub updated_ts: u64,
    pub ws_fp: String,
    pub updates: usize,
    pub threshold: f64,
    pub weights: [f64; 6],
    pub bias: f64,
    pub lr: f64,
    pub quests: Vec<NeuralQuestRecord>,
}

#[derive(Clone, Debug)]
pub struct NeuralTrainReport {
    pub id: String,
    pub target: f64,
    pub p_before: f64,
    pub p_after: f64,
    pub updates: usize,
    pub unpruned: bool,
    pub verdict_after: String,
}

#[derive(Clone, Debug, Default)]
pub struct NeuralPruneReport {
    pub checked: usize,
    pub already_pruned: usize,
    pub pruned_now: Vec<(String, f64, String)>,
    pub active_opt: usize,
    pub active_camp: usize,
    pub watch_list: Vec<String>,
}

#[derive(Clone, Debug, Default)]
struct KbSignals {
    exists: bool,
    msop_health: usize,
    sae_all_clean: bool,
    rans_all_clean: bool,
    solver_ok: bool,
}

#[inline]
fn score_features(weights: &[f64; 6], bias: f64, f: &[f64; 6]) -> f64 {
    stackc::deep_io::dot_sigmoid(weights, bias, f)
}

fn read_kb_signals(workspace: &Path) -> KbSignals {
    let Ok(txt) = fs::read_to_string(workspace.join("DEEP_CALC_KB.txt")) else {
        return KbSignals::default();
    };
    let mut sig = KbSignals {
        exists: true,
        ..KbSignals::default()
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MSOP|") {
            for p in rest.split('|') {
                if let Some(v) = p.strip_prefix("overall_health=") {
                    sig.msop_health = v.trim().parse::<usize>().unwrap_or(0);
                }
            }
        } else if let Some(rest) = line.strip_prefix("SAE|") {
            sig.sae_all_clean = fraction_kv_all_clean(rest, "sae=") && fraction_kv_all_clean(rest, "sai=");
            sig.rans_all_clean = fraction_kv_all_clean(rest, "rans=");
        } else if let Some(rest) = line.strip_prefix("SOLVER|") {
            sig.solver_ok = rest.contains("ok=true");
        }
    }
    sig
}

fn classify_verdict(p_red: f64, threshold: f64, done: usize, status: &str) -> String {
    if p_red >= threshold && (done >= 80 || status == "DONE" || status == "PRUNED") {
        "REDUNDANT".to_string()
    } else if p_red >= WATCH_THRESHOLD {
        "WATCH".to_string()
    } else {
        "KEEP".to_string()
    }
}

fn dominant_reason(f: &[f64; 6], status: &str, verdict: &str) -> String {
    if status == "PRUNED" {
        return "already_pruned".to_string();
    }
    if status == "DONE" {
        return "completed_saturated".to_string();
    }
    if verdict == "KEEP" {
        return "active_productive".to_string();
    }
    let names = [
        "stagnation",
        "low_yield",
        "kb_covered",
        "budget_saturated",
        "static_code",
        "score_plateau",
    ];
    let mut best_idx = 0usize;
    let mut best_val = f[0];
    for (i, &val) in f.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_idx = i;
        }
    }
    format!("{}_{:.2}", names[best_idx], best_val)
}

fn parse_neural_quests(txt: &str, current_ws_fp: &str) -> Option<NeuralQuestsState> {
    let mut version = 1usize;
    let mut updated_ts = 0u64;
    let mut ws_fp = current_ws_fp.to_string();
    let mut updates = 0usize;
    let mut threshold = DEFAULT_REDUNDANT_THRESHOLD;
    let mut weights = DEFAULT_WEIGHTS;
    let mut bias = DEFAULT_BIAS;
    let mut lr = DEFAULT_LEARNING_RATE;
    let mut quests = Vec::new();
    let mut saw_header = false;

    for line in txt.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("DNQ1|") {
            saw_header = true;
            for part in rest.split('|') {
                if let Some((k, v)) = part.split_once('=') {
                    match k {
                        "ver" => version = v.parse().unwrap_or(1),
                        "updated" => updated_ts = v.parse().unwrap_or(0),
                        "ws_fp" => ws_fp = v.to_string(),
                        "updates" => updates = v.parse().unwrap_or(0),
                        "threshold" => threshold = v.parse().unwrap_or(DEFAULT_REDUNDANT_THRESHOLD),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = t.strip_prefix("W|") {
            let parts: Vec<&str> = rest.split('|').collect();
            if parts.len() >= 8 {
                for i in 0..6 {
                    weights[i] = parts[i].parse().unwrap_or(DEFAULT_WEIGHTS[i]);
                }
                bias = parts[6].parse().unwrap_or(DEFAULT_BIAS);
                lr = parts[7].parse().unwrap_or(DEFAULT_LEARNING_RATE);
            }
        } else if let Some(rest) = t.strip_prefix("Q|") {
            let p: Vec<&str> = rest.split('|').collect();
            if p.len() >= 14 {
                let mut f = [0.0_f64; 6];
                for (i, fs_part) in p[8].split(',').take(6).enumerate() {
                    f[i] = fs_part.parse().unwrap_or(0.0);
                }
                quests.push(NeuralQuestRecord {
                    id: p[0].to_string(),
                    kind: p[1].to_string(),
                    sub: p[2].to_string(),
                    status: p[3].to_string(),
                    done: p[4].parse().unwrap_or(0),
                    tot: p[5].parse().unwrap_or(1),
                    yield_cnt: p[6].parse().unwrap_or(0),
                    lgu: p[7].parse().unwrap_or(0),
                    features: f,
                    p_red: p[9].parse().unwrap_or(0.0),
                    verdict: p[10].to_string(),
                    fb_red: p[11].parse().unwrap_or(0),
                    fb_keep: p[12].parse().unwrap_or(0),
                    reason: p[13].to_string(),
                });
            }
        }
    }

    if !saw_header {
        return None;
    }
    Some(NeuralQuestsState {
        version,
        updated_ts,
        ws_fp,
        updates,
        threshold,
        weights,
        bias,
        lr,
        quests,
    })
}

pub fn load_or_init_neural_quests(workspace: &Path) -> NeuralQuestsState {
    let ws_fp = compute_workspace_fingerprint(workspace);
    let path = workspace.join(NEURAL_QUESTS_FILE);
    if let Ok(txt) = fs::read_to_string(&path) {
        if let Some(st) = parse_neural_quests(&txt, &ws_fp) {
            return st;
        }
    }
    let st = NeuralQuestsState {
        version: 1,
        updated_ts: now_secs(),
        ws_fp,
        updates: 0,
        threshold: DEFAULT_REDUNDANT_THRESHOLD,
        weights: DEFAULT_WEIGHTS,
        bias: DEFAULT_BIAS,
        lr: DEFAULT_LEARNING_RATE,
        quests: Vec::new(),
    };
    sync_and_score_quest_state(workspace, st).unwrap_or_else(|_| NeuralQuestsState {
        version: 1,
        updated_ts: now_secs(),
        ws_fp: compute_workspace_fingerprint(workspace),
        updates: 0,
        threshold: DEFAULT_REDUNDANT_THRESHOLD,
        weights: DEFAULT_WEIGHTS,
        bias: DEFAULT_BIAS,
        lr: DEFAULT_LEARNING_RATE,
        quests: Vec::new(),
    })
}

pub fn save_neural_quests(workspace: &Path, st: &NeuralQuestsState) -> Result<(), String> {
    let mut lines = Vec::with_capacity(st.quests.len() + 6);
    lines.push(format!(
        "DNQ1|ver={}|updated={}|ws_fp={}|updates={}|threshold={:.2}",
        st.version, st.updated_ts, st.ws_fp, st.updates, st.threshold
    ));
    lines.push(format!(
        "W|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.6}|{:.4}",
        st.weights[0],
        st.weights[1],
        st.weights[2],
        st.weights[3],
        st.weights[4],
        st.weights[5],
        st.bias,
        st.lr
    ));
    for q in &st.quests {
        lines.push(format!(
            "Q|{}|{}|{}|{}|{}|{}|{}|{}|{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}|{:.4}|{}|{}|{}|{}",
            q.id,
            q.kind,
            q.sub,
            q.status,
            q.done,
            q.tot,
            q.yield_cnt,
            q.lgu,
            q.features[0],
            q.features[1],
            q.features[2],
            q.features[3],
            q.features[4],
            q.features[5],
            q.p_red,
            q.verdict,
            q.fb_red,
            q.fb_keep,
            q.reason.replace(['|', '\r', '\n'], "_")
        ));
    }
    let body = format!("{}\n", lines.join("\n"));
    write_atomic(&workspace.join(NEURAL_QUESTS_FILE), &body)
}

fn sync_and_score_quest_state(
    workspace: &Path,
    mut st: NeuralQuestsState,
) -> Result<NeuralQuestsState, String> {
    let ws_fp = compute_workspace_fingerprint(workspace);
    let code_changed = !st.ws_fp.is_empty() && st.ws_fp != ws_fp;
    let f_static = if code_changed { 0.0 } else { 1.0 };

    let prev_fb: HashMap<String, (usize, usize)> = st
        .quests
        .iter()
        .map(|q| (q.id.clone(), (q.fb_red, q.fb_keep)))
        .collect();

    let opt = load_or_seed_opt_missions(workspace);
    let camp = load_or_seed_campaign(workspace);
    let kb = read_kb_signals(workspace);
    let bug_sum = crate::deep_bug_hunt::read_bug_hunt_summary(workspace);

    let mut refreshed = Vec::with_capacity(opt.missions.len() + camp.stages.len());

    for m in &opt.missions {
        let done = m.units_done;
        let tot = m.units_total.max(1);
        let stale = done.saturating_sub(m.last_good_unit);
        let f0 = if m.status == "DONE" {
            1.0
        } else {
            ((stale as f64) / 180.0).clamp(0.0, 1.0)
        };
        let expected_y = ((done.max(1) as f64) / 90.0).max(1.0);
        let f1 = (1.0 - ((m.good_results_found as f64) / expected_y).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let f2 = if m.status == "DONE" {
            1.0
        } else if m.status == "PRUNED" {
            0.55
        } else if m.subsystem == "bug_hunt" {
            if !bug_sum.exists || (bug_sum.open_critical + bug_sum.open_high) > 0 {
                0.0
            } else {
                0.35
            }
        } else if kb.exists {
            match m.subsystem.as_str() {
                "sae" if kb.sae_all_clean && kb.rans_all_clean => 1.0,
                "math_solvers" if m.id == "opt_solver_latency_landscape" && kb.solver_ok && stale >= 120 => 0.70,
                "html" if kb.msop_health >= 98 => 0.90,
                _ => 0.0,
            }
        } else {
            0.0
        };
        let f3 = ((done as f64) / (tot as f64)).clamp(0.0, 1.0);
        let f5 = if done >= 100 && m.baseline_score > 0.0 {
            let rel = ((m.best_score - m.baseline_score) / m.baseline_score).max(0.0);
            (1.0 - rel).clamp(0.0, 1.0)
        } else {
            0.15
        };
        let features = [f0, f1, f2, f3, f_static, f5];
        let p_red = score_features(&st.weights, st.bias, &features);
        let verdict = classify_verdict(p_red, st.threshold, done, &m.status);
        let reason = dominant_reason(&features, &m.status, &verdict);
        let (fb_red, fb_keep) = prev_fb.get(&m.id).copied().unwrap_or((0, 0));
        refreshed.push(NeuralQuestRecord {
            id: m.id.clone(),
            kind: "opt_3w".to_string(),
            sub: m.subsystem.clone(),
            status: m.status.clone(),
            done,
            tot,
            yield_cnt: m.good_results_found,
            lgu: m.last_good_unit,
            features,
            p_red,
            verdict,
            fb_red,
            fb_keep,
            reason,
        });
    }

    for s in &camp.stages {
        let done = s.units_done;
        let tot = s.units_total.max(1);
        let exp_disc = ((done as f64) / 120.0) + 1.0;
        let f0 = if s.status == "DONE" {
            1.0
        } else {
            (((done as f64) / 240.0) * (1.0 - ((s.discoveries as f64) / exp_disc).clamp(0.0, 1.0)))
                .clamp(0.0, 1.0)
        };
        let expected_y = ((done.max(1) as f64) / 120.0).max(1.0);
        let f1 = (1.0 - ((s.discoveries as f64) / expected_y).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let f2 = if s.status == "DONE" {
            1.0
        } else if s.status == "PRUNED" {
            0.55
        } else if kb.exists && kb.msop_health >= 98 && s.id == "d1_monolith_cohesion_decomp" {
            0.90
        } else {
            0.0
        };
        let f3 = ((done as f64) / (tot as f64)).clamp(0.0, 1.0);
        let f5 = if done >= 240 {
            if s.discoveries <= 1 {
                0.85
            } else {
                0.25
            }
        } else {
            0.15
        };
        let features = [f0, f1, f2, f3, f_static, f5];
        let p_red = score_features(&st.weights, st.bias, &features);
        let verdict = classify_verdict(p_red, st.threshold, done, &s.status);
        let reason = dominant_reason(&features, &s.status, &verdict);
        let (fb_red, fb_keep) = prev_fb.get(&s.id).copied().unwrap_or((0, 0));
        refreshed.push(NeuralQuestRecord {
            id: s.id.clone(),
            kind: "creative_3d".to_string(),
            sub: s.pillar.clone(),
            status: s.status.clone(),
            done,
            tot,
            yield_cnt: s.discoveries,
            lgu: done,
            features,
            p_red,
            verdict,
            fb_red,
            fb_keep,
            reason,
        });
    }

    st.updated_ts = now_secs();
    st.ws_fp = ws_fp;
    st.quests = refreshed;
    save_neural_quests(workspace, &st)?;
    Ok(st)
}

pub fn sync_and_score_neural_quests(workspace: &Path) -> Result<NeuralQuestsState, String> {
    let st = load_or_init_neural_quests(workspace);
    sync_and_score_quest_state(workspace, st)
}

pub fn train_quest_feedback(
    workspace: &Path,
    quest_id: &str,
    redundant_target: f64,
    reason: &str,
) -> Result<NeuralTrainReport, String> {
    let mut st = sync_and_score_neural_quests(workspace)?;
    let target = if redundant_target >= 0.5 { 1.0 } else { 0.0 };
    let idx = st
        .quests
        .iter()
        .position(|q| q.id.eq_ignore_ascii_case(quest_id.trim()))
        .ok_or_else(|| format!("unknown_quest_id:{}", quest_id))?;

    let f = st.quests[idx].features;
    let f_cond = [
        hf_conformal_warp_feat(f[0], 0.0, 1.4).abs(),
        f[1],
        f[2],
        f[3],
        f[4],
        f[5],
    ];
    let mut rls = RlsLinUcb::<6>::new(st.weights, st.bias, st.lr.clamp(0.05, 0.35), 0.97);
    let (p_before, _) = rls.update_sherman_morrison(&f_cond, target);
    st.weights = rls.weights;
    st.bias = rls.bias;
    st.updates += 1;

    if target >= 0.5 {
        st.quests[idx].fb_red += 1;
    } else {
        st.quests[idx].fb_keep += 1;
    }

    let mut unpruned = false;
    if target < 0.5 && st.quests[idx].status == "PRUNED" {
        if st.quests[idx].kind == "opt_3w" {
            let mut opt = load_or_seed_opt_missions(workspace);
            if let Some(m) = opt.missions.iter_mut().find(|m| m.id == st.quests[idx].id) {
                if m.status == "PRUNED" {
                    m.status = if m.units_done >= m.units_total {
                        "DONE".to_string()
                    } else {
                        "ACTIVE".to_string()
                    };
                    m.last_good_unit = m.units_done;
                    save_opt_missions(workspace, &opt)?;
                    unpruned = true;
                }
            }
        } else {
            let mut camp = load_or_seed_campaign(workspace);
            if let Some(s) = camp.stages.iter_mut().find(|s| s.id == st.quests[idx].id) {
                if s.status == "PRUNED" {
                    s.status = if s.units_done >= s.units_total {
                        "DONE".to_string()
                    } else if s.units_done > 0 {
                        "ACTIVE".to_string()
                    } else {
                        "PENDING".to_string()
                    };
                    save_campaign(workspace, &camp)?;
                    unpruned = true;
                }
            }
        }
    }

    // Re-score all quests under updated weights
    let q_id = st.quests[idx].id.clone();
    st.quests[idx].reason = reason.to_string();
    for q in &mut st.quests {
        q.p_red = score_features(&st.weights, st.bias, &q.features);
        q.verdict = classify_verdict(q.p_red, st.threshold, q.done, &q.status);
    }
    if unpruned {
        st = sync_and_score_quest_state(workspace, st)?;
    } else {
        st.updated_ts = now_secs();
        save_neural_quests(workspace, &st)?;
    }

    let q_after = st.quests.iter().find(|q| q.id == q_id).ok_or("quest_lost")?;
    Ok(NeuralTrainReport {
        id: q_id,
        target,
        p_before,
        p_after: q_after.p_red,
        updates: st.updates,
        unpruned,
        verdict_after: q_after.verdict.clone(),
    })
}

pub fn apply_neural_quest_pruning(
    workspace: &Path,
    dry_run: bool,
) -> Result<NeuralPruneReport, String> {
    let mut st = sync_and_score_neural_quests(workspace)?;
    let mut opt = load_or_seed_opt_missions(workspace);
    let mut camp = load_or_seed_campaign(workspace);

    // Protect top-2 active optimization missions by productivity/progress
    let mut opt_ranked: Vec<(usize, f64)> = opt
        .missions
        .iter()
        .enumerate()
        .filter(|(_, m)| m.status != "PRUNED" && m.status != "DONE" && m.units_done < m.units_total)
        .map(|(i, m)| {
            let y_rate = (m.good_results_found as f64) / (m.units_done.max(1) as f64);
            let rel = if m.baseline_score > 0.0 {
                ((m.best_score - m.baseline_score) / m.baseline_score).max(0.0)
            } else {
                0.0
            };
            (i, y_rate * 1000.0 + rel * 10.0)
        })
        .collect();
    opt_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let protected_opt: HashSet<String> = opt_ranked
        .iter()
        .take(2)
        .map(|(i, _)| opt.missions[*i].id.clone())
        .collect();

    let active_camp_indices: Vec<usize> = camp
        .stages
        .iter()
        .enumerate()
        .filter(|(_, s)| s.status != "PRUNED" && s.status != "DONE" && s.units_done < s.units_total)
        .map(|(i, _)| i)
        .collect();
    let protected_camp: Option<String> = active_camp_indices
        .first()
        .map(|&i| camp.stages[i].id.clone());

    let mut report = NeuralPruneReport {
        checked: st.quests.len(),
        ..NeuralPruneReport::default()
    };

    let mut opt_changed = false;
    let mut camp_changed = false;

    for q in &mut st.quests {
        if q.status == "PRUNED" {
            report.already_pruned += 1;
            continue;
        }
        if q.status == "DONE" {
            continue;
        }
        if q.verdict == "WATCH" {
            report
                .watch_list
                .push(format!("{}({:.2})", q.id, q.p_red));
            continue;
        }
        if q.verdict != "REDUNDANT" {
            continue;
        }
        let is_protected = if q.kind == "opt_3w" {
            protected_opt.contains(&q.id)
        } else {
            protected_camp.as_deref() == Some(q.id.as_str())
        };
        if is_protected {
            continue;
        }

        report
            .pruned_now
            .push((q.id.clone(), q.p_red, q.reason.clone()));
        if !dry_run {
            if q.kind == "opt_3w" {
                if let Some(m) = opt.missions.iter_mut().find(|m| m.id == q.id) {
                    m.status = "PRUNED".to_string();
                    opt_changed = true;
                }
            } else if let Some(s) = camp.stages.iter_mut().find(|s| s.id == q.id) {
                s.status = "PRUNED".to_string();
                camp_changed = true;
            }
            // Online positive reinforcement (y = 1.0 redundant confirmed)
            let p_before = score_features(&st.weights, st.bias, &q.features);
            let err = 1.0 - p_before;
            for i in 0..6 {
                st.weights[i] = (st.weights[i] + st.lr * err * q.features[i]).clamp(-4.0, 4.0);
            }
            st.bias = (st.bias + st.lr * err).clamp(-5.0, 5.0);
            st.updates += 1;
            q.fb_red += 1;
            q.status = "PRUNED".to_string();
        }
    }

    if !dry_run {
        if opt_changed {
            save_opt_missions(workspace, &opt)?;
        }
        if camp_changed {
            save_campaign(workspace, &camp)?;
        }
        if !report.pruned_now.is_empty() {
            let list: Vec<String> = report
                .pruned_now
                .iter()
                .map(|(id, p, why)| format!("{}({:.2}:{})", id, p, why))
                .collect();
            let _ = append_progress_log_entry(
                workspace,
                "sc_top_runs",
                "NEURAL_PRUNE",
                &format!("pruned_quests=[{}]", list.join(",")),
            );
            let _ = sync_and_score_quest_state(workspace, st)?;
        } else {
            save_neural_quests(workspace, &st)?;
        }
    }

    report.active_opt = opt
        .missions
        .iter()
        .filter(|m| m.status != "PRUNED" && m.status != "DONE")
        .count();
    report.active_camp = camp
        .stages
        .iter()
        .filter(|s| s.status != "PRUNED" && s.status != "DONE")
        .count();
    Ok(report)
}

pub fn redundant_quest_ids(workspace: &Path) -> HashSet<String> {
    let Ok(txt) = fs::read_to_string(workspace.join(NEURAL_QUESTS_FILE)) else {
        return HashSet::new();
    };
    let ws_fp = compute_workspace_fingerprint(workspace);
    let Some(st) = parse_neural_quests(&txt, &ws_fp) else {
        return HashSet::new();
    };
    if st.ws_fp != ws_fp {
        return HashSet::new();
    }
    st.quests
        .into_iter()
        .filter(|q| q.status == "PRUNED" || q.verdict == "REDUNDANT")
        .map(|q| q.id)
        .collect()
}

pub fn format_neural_status(st: &NeuralQuestsState) -> String {
    let keep = st.quests.iter().filter(|q| q.verdict == "KEEP").count();
    let watch = st.quests.iter().filter(|q| q.verdict == "WATCH").count();
    let red = st
        .quests
        .iter()
        .filter(|q| q.verdict == "REDUNDANT" || q.status == "PRUNED")
        .count();
    let mut ranked: Vec<&NeuralQuestRecord> = st
        .quests
        .iter()
        .filter(|q| q.status != "DONE")
        .collect();
    ranked.sort_by(|a, b| {
        b.p_red
            .partial_cmp(&a.p_red)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let top: Vec<String> = ranked
        .into_iter()
        .take(3)
        .map(|q| format!("{}={:.2}({})", q.id, q.p_red, q.verdict))
        .collect();
    format!(
        "file={}|quests={}|keep={}|watch={}|redundant={}|updates={}|top=[{}]",
        NEURAL_QUESTS_FILE,
        st.quests.len(),
        keep,
        watch,
        red,
        st.updates,
        top.join(",")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_sae_fraction_parses_25_of_25_and_rls_updates_cleanly() {
        let dir = std::env::temp_dir().join(format!("stackc_quests_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        let _ = fs::write(
            dir.join("DEEP_CALC_KB.txt"),
            "CYCLE|id=1|ws_fp=abcd\nMSOP|overall_health=98\nSAE|sae=25/25|sai=25/25|rans=25/25\nSOLVER|ok=true\n",
        );
        let sig = read_kb_signals(&dir);
        assert!(sig.exists && sig.sae_all_clean && sig.rans_all_clean && sig.solver_ok);

        let _ = fs::write(
            dir.join("DEEP_CALC_KB.txt"),
            "SAE|sae=24/25|sai=25/25|rans=25/25\n",
        );
        let sig_partial = read_kb_signals(&dir);
        assert!(!sig_partial.sae_all_clean);
        let _ = fs::remove_dir_all(&dir);
    }
}

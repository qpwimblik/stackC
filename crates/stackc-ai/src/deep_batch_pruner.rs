//! Live Batch Assessment and Diminishing-Returns Search Pruner for `sc_top_runs` +
//! `sc_top_runs_deep_calc`.
//!
//! Assesses incoming `sc_top_runs` batch DSL against live `deep_calc` state (`DEEP_CALC_KB.txt`,
//! `DEEP_CALC_OPT_MISSIONS.txt`, and `DEEP_CALC_BATCH_PRUNE_STATE.txt`) and removes duplicate,
//! KB-covered, mission-pruned, or zero-gain saturated search steps while preserving mutating or
//! state-changing actions and automatically reactivating whenever workspace code changes.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

use crate::deep_calc::read_deep_calc_kb;
use stackc::deep_io::{compute_workspace_fingerprint, now_secs};
pub use stackc::deep_io::{
    append_progress_log_entry, read_progress_log_tail, DEEP_CALC_PROGRESS_LOG_FILE,
};
use stackc::deep_neuro_math::{
    baltrit64_text_signature, fraction_kv_all_clean, infer_symbolic_op_profile,
    semantic_baltrit_duplicate, verify_and_schedule_batch, BalTrit64, SymbolicBatchOp,
    SymbolicScheduleReport,
};
use crate::deep_opt_missions::load_or_seed_opt_missions;
use stackc::sae;

pub const BATCH_PRUNE_STATE_FILE: &str = "DEEP_CALC_BATCH_PRUNE_STATE.txt";

#[derive(Clone, Debug)]
pub struct BatchOpVerdict {
    pub op: String,
    pub kept: bool,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct BatchAssessment {
    pub ws_fp: String,
    pub kb_cycle: usize,
    pub kb_fresh: bool,
    pub original_count: usize,
    pub kept_ops: Vec<String>,
    pub pruned_ops: Vec<(String, String)>,
    pub verdicts: Vec<BatchOpVerdict>,
    pub pruned_dsl: String,
}

#[derive(Clone, Debug)]
pub struct PruneMemoryEntry {
    pub op_hash: String,
    pub ws_fp: String,
    pub out_hash: String,
    pub streak: usize,
    pub last_ts: u64,
    pub last_op: String,
}

/// Splits standard `sc_top_runs` batch DSL on `;;` or newline.
pub fn split_dsl_ops(dsl: &str) -> Vec<String> {
    let mut out = Vec::new();
    for seg in dsl.split(";;") {
        for line in seg.lines() {
            let t = line.trim();
            if !t.is_empty() && !t.starts_with('#') {
                out.push(t.to_string());
            }
        }
    }
    out
}

/// Splits inline op lists passed inside `U:deep(assess_batch, ...)` using `;` or `|` as fallback.
pub fn split_inline_batch_arg(raw: &str) -> Vec<String> {
    if raw.contains(";;") || raw.contains('\n') {
        return split_dsl_ops(raw);
    }
    raw.split([';', '|'])
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}

fn canonical_op_key(op: &str) -> String {
    let mut out = String::with_capacity(op.len());
    let mut prev_ws = false;
    for ch in op.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_ws = false;
        }
    }
    out
}

pub fn is_mutating_op(op: &str) -> bool {
    let c = canonical_op_key(op);
    c.starts_with("a:exec(")
        || c.starts_with("k:add")
        || c.starts_with("k:learn")
        || c.starts_with("k:reset")
        || c.starts_with("u:deep(run")
        || c.starts_with("u:deep(cycle")
        || c.starts_with("u:deep(evolve)")
        || c.starts_with("u:deep(evolve_track")
        || c.starts_with("u:deep(evolve_roll")
        || c.starts_with("u:deep(evolve_prune")
        || c.starts_with("u:deep(evolve_unprune")
        || c.starts_with("u:evolve(run")
        || c.starts_with("u:evolve(track")
        || c.starts_with("u:evolve(roll")
        || c.starts_with("u:evolve(prune)")
        || c.starts_with("u:evolve(unprune")
        || c.starts_with("u:deep(bug")
        || c.starts_with("u:deep(arch")
        || c.starts_with("u:arch(")
        || c.starts_with("u:deep(brains")
        || c.starts_with("u:deep(prune_logs")
        || c.starts_with("u:deep(work_update")
        || c.starts_with("u:deep(work_add")
        || c.starts_with("u:deep(work_pause")
        || c.starts_with("u:deep(work_resume")
        || c.starts_with("u:deep(work_remove")
        || c.starts_with("u:deep(work_roll")
        || c.starts_with("u:deep(work_reset")
        || c.starts_with("u:deep(pipe_add")
        || c.starts_with("u:deep(pipe_promote")
        || c.starts_with("u:deep(pipe_train")
        || c.starts_with("u:deep(neural_prune")
        || c.starts_with("u:deep(neural_keep")
        || c.starts_with("u:deep(neural_train")
        || c.starts_with("u:results(step")
        || c.starts_with("u:results(seed")
        || c.starts_with("u:results(reset")
        || c.starts_with("u:results(harvest")
        || c.starts_with("u:results(prune")
        || c.starts_with("u:results(unprune")
        || c.starts_with("u:campaign(step")
        || c.starts_with("u:campaign(seed")
        || c.starts_with("u:campaign(reset")
        || c.starts_with("u:journal(")
        || c.starts_with("u:work(done")
        || c.starts_with("u:work(lease")
        || c.starts_with("u:work(hold")
        || c.starts_with("u:work(focus")
        || c.starts_with("u:work(harvest")
        || c.starts_with("u:brew(start")
        || c.starts_with("u:brew(resume")
        || c.starts_with("u:brew(lease")
        || c.starts_with("u:brew(hold")
        || c.starts_with("u:brew(focus")
        || c.starts_with("u:brew(harvest")
}

pub fn is_control_or_mutating_op(op: &str) -> bool {
    let c = canonical_op_key(op);
    is_mutating_op(op)
        || c.starts_with("u:deep")
        || c.starts_with("u:evolve")
        || c.starts_with("u:arch")
        || c.starts_with("u:work")
        || c.starts_with("u:brew")
        || c.starts_with("u:results")
        || c.starts_with("u:missions")
        || c.starts_with("u:campaign")
        || c.starts_with("u:journal")
        || c.starts_with("u:save")
}

fn read_kb_ws_fp(workspace: &Path) -> String {
    let Ok(txt) = fs::read_to_string(workspace.join("DEEP_CALC_KB.txt")) else {
        return String::new();
    };
    let Some(first) = txt.lines().next() else {
        return String::new();
    };
    for part in first.split('|') {
        if let Some(val) = part.strip_prefix("ws_fp=") {
            return val.to_string();
        }
    }
    String::new()
}

fn load_prune_memory(workspace: &Path) -> BTreeMap<String, PruneMemoryEntry> {
    let mut map = BTreeMap::new();
    let Ok(txt) = fs::read_to_string(workspace.join(BATCH_PRUNE_STATE_FILE)) else {
        return map;
    };
    for line in txt.lines() {
        let Some(rest) = line.strip_prefix("PRUNE1|") else {
            continue;
        };
        let mut e = PruneMemoryEntry {
            op_hash: String::new(),
            ws_fp: String::new(),
            out_hash: String::new(),
            streak: 0,
            last_ts: 0,
            last_op: String::new(),
        };
        for kv in rest.split('|') {
            if let Some((k, v)) = kv.split_once('=') {
                match k {
                    "op_hash" => e.op_hash = v.to_string(),
                    "ws_fp" => e.ws_fp = v.to_string(),
                    "out_hash" => e.out_hash = v.to_string(),
                    "streak" => e.streak = v.parse().unwrap_or(0),
                    "last_ts" => e.last_ts = v.parse().unwrap_or(0),
                    "last_op" => e.last_op = v.to_string(),
                    _ => {}
                }
            }
        }
        if !e.op_hash.is_empty() {
            map.insert(e.op_hash.clone(), e);
        }
    }
    map
}

fn save_prune_memory(workspace: &Path, mem: &BTreeMap<String, PruneMemoryEntry>) -> Result<(), String> {
    let p = workspace.join(BATCH_PRUNE_STATE_FILE);
    let mut lines = vec![
        "# sc_top_runs_deep_calc live batch diminishing-returns memory".to_string(),
    ];
    for e in mem.values() {
        lines.push(format!(
            "PRUNE1|op_hash={}|ws_fp={}|out_hash={}|streak={}|last_ts={}|last_op={}",
            e.op_hash,
            e.ws_fp,
            e.out_hash,
            e.streak,
            e.last_ts,
            e.last_op.replace(['|', '\r', '\n'], " ")
        ));
    }
    let tmp = workspace.join(format!("{}.tmp.{}", BATCH_PRUNE_STATE_FILE, std::process::id()));
    fs::write(&tmp, lines.join("\n") + "\n").map_err(|e| format!("write_prune_state:{}", e))?;
    let _ = fs::remove_file(&p);
    fs::rename(&tmp, &p).map_err(|e| format!("rename_prune_state:{}", e))
}

fn strip_leading_idx(line: &str) -> String {
    line.lines()
        .map(|l| match l.split_once('|') {
            Some((prefix, rest)) if !prefix.is_empty() && prefix.chars().all(|c| c.is_ascii_digit()) => rest,
            _ => l,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn mission_id_for_op(canon: &str) -> Option<&'static str> {
    if canon == "u:sweep(sae)" {
        Some("opt_sae_rans_codec_tune")
    } else if canon == "u:sweep(fiber)" || canon == "y:hfpart(fiber)" {
        Some("opt_fiber_aniso_envelope")
    } else if canon == "u:sweep(hyperfocal)" {
        Some("opt_hyperfocal_quant_lut")
    } else if canon == "y:ecstatica(profile)" || canon == "y:ecstatica(models_profile)" {
        Some("opt_ecstatica_tile_budget")
    } else if canon == "y:html_audit(all)" {
        Some("opt_html_monolith_trimmer")
    } else if canon == "o:all" {
        Some("opt_compiler_inline_cache")
    } else if canon.starts_with("u:deep(bugs") || canon.starts_with("u:deep(bug_hunt") {
        Some("opt_codebase_bug_hunt")
    } else {
        None
    }
}

/// Assesses an incoming batch DSL string (or explicit op list) against live `deep_calc` KB,
/// mission status (`PRUNED`), duplicates, and diminishing-returns saturation memory.
pub fn assess_and_prune_ops(workspace: &Path, ops: &[String]) -> BatchAssessment {
    let cfg = stackc::sae_updater::default_config_for_dir(workspace, workspace);
    let _ = cfg;
    let dc_cfg = crate::deep_calc::default_config_for_dir(workspace, workspace);
    let ws_fp = compute_workspace_fingerprint(workspace);
    let kb = read_deep_calc_kb(&dc_cfg);
    let kb_ws_fp = read_kb_ws_fp(workspace);
    let kb_fresh = kb.exists && !kb_ws_fp.is_empty() && kb_ws_fp == ws_fp;

    let missions = load_or_seed_opt_missions(workspace);
    let pruned_missions: HashSet<String> = missions
        .missions
        .iter()
        .filter(|m| m.status == "PRUNED")
        .map(|m| m.id.clone())
        .collect();
    let neural_redundant = crate::deep_neural_quests::redundant_quest_ids(workspace);

    let mem = load_prune_memory(workspace);
    let mut seen_readonly: HashSet<String> = HashSet::new();
    let mut seen_readonly_sigs: Vec<BalTrit64> = Vec::new();
    let mut saw_mutating = false;
    let mut kept_ops = Vec::new();
    let mut pruned_ops = Vec::new();
    let mut verdicts = Vec::new();

    for op in ops {
        let canon = canonical_op_key(op);
        let control_or_mut = is_control_or_mutating_op(op);

        if is_mutating_op(op) {
            saw_mutating = true;
            seen_readonly.clear();
            seen_readonly_sigs.clear();
            kept_ops.push(op.clone());
            verdicts.push(BatchOpVerdict {
                op: op.clone(),
                kept: true,
                reason: "mutating_preserved".into(),
            });
            continue;
        }

        if !control_or_mut && !seen_readonly.insert(canon.clone()) {
            let reason = "duplicate_in_batch".to_string();
            pruned_ops.push((op.clone(), reason.clone()));
            verdicts.push(BatchOpVerdict {
                op: op.clone(),
                kept: false,
                reason,
            });
            continue;
        }

        if !control_or_mut {
            let cand_sig = baltrit64_text_signature(&canon);
            if semantic_baltrit_duplicate(cand_sig, &seen_readonly_sigs, 0.94).is_some() {
                let reason = "semantic_duplicate_baltrit64".to_string();
                pruned_ops.push((op.clone(), reason.clone()));
                verdicts.push(BatchOpVerdict {
                    op: op.clone(),
                    kept: false,
                    reason,
                });
                continue;
            }
            seen_readonly_sigs.push(cand_sig);
        }

        if control_or_mut {
            kept_ops.push(op.clone());
            verdicts.push(BatchOpVerdict {
                op: op.clone(),
                kept: true,
                reason: "control_preserved".into(),
            });
            continue;
        }

        if kb_fresh && !saw_mutating {
            let kb_reason = if canon == "u:sweep(fiber)" && !kb.fiber_line.is_empty() {
                Some("fresh_kb_covered:fiber")
            } else if canon == "u:sweep(hyperfocal)" && !kb.hyperfocal_line.is_empty() {
                Some("fresh_kb_covered:hyperfocal")
            } else if canon == "a:audit(all)"
                && fraction_kv_all_clean(&kb.sae_line, "sae=")
                && fraction_kv_all_clean(&kb.sae_line, "sai=")
            {
                Some("fresh_kb_covered:sae_clean")
            } else if canon == "c3:satbench" && kb.solver_line.contains("ok=true") {
                Some("fresh_kb_covered:solver_ok")
            } else {
                None
            };
            if let Some(r) = kb_reason {
                let reason = r.to_string();
                pruned_ops.push((op.clone(), reason.clone()));
                verdicts.push(BatchOpVerdict {
                    op: op.clone(),
                    kept: false,
                    reason,
                });
                continue;
            }
        }

        if !saw_mutating {
            if let Some(mid) = mission_id_for_op(&canon) {
                if pruned_missions.contains(mid) {
                    let reason = format!("mission_pruned:{}", mid);
                    pruned_ops.push((op.clone(), reason.clone()));
                    verdicts.push(BatchOpVerdict {
                        op: op.clone(),
                        kept: false,
                        reason,
                    });
                    continue;
                }
                if neural_redundant.contains(mid) {
                    let reason = format!("neural_quest_redundant:{}", mid);
                    pruned_ops.push((op.clone(), reason.clone()));
                    verdicts.push(BatchOpVerdict {
                        op: op.clone(),
                        kept: false,
                        reason,
                    });
                    continue;
                }
            }

            let op_hash = sae::sc_sha256_str(&canon);
            if let Some(entry) = mem.get(&op_hash) {
                if entry.ws_fp == ws_fp && entry.streak >= 2 {
                    let reason = format!("saturated_zero_gain_streak={}", entry.streak);
                    pruned_ops.push((op.clone(), reason.clone()));
                    verdicts.push(BatchOpVerdict {
                        op: op.clone(),
                        kept: false,
                        reason,
                    });
                    continue;
                }
            }
        }

        kept_ops.push(op.clone());
        verdicts.push(BatchOpVerdict {
            op: op.clone(),
            kept: true,
            reason: "active_search".into(),
        });
    }

    let pruned_dsl = kept_ops.join(";; ");
    BatchAssessment {
        ws_fp,
        kb_cycle: kb.cycle_id,
        kb_fresh,
        original_count: ops.len(),
        kept_ops,
        pruned_ops,
        verdicts,
        pruned_dsl,
    }
}

pub fn assess_and_prune_batch(workspace: &Path, dsl: &str) -> BatchAssessment {
    let ops = split_dsl_ops(dsl);
    assess_and_prune_ops(workspace, &ops)
}

/// Records outcomes `(op_str, output_text)` for read-only search ops so unchanged outputs on an
/// unchanged workspace accumulate diminishing-returns streaks and auto-prune on subsequent passes.
pub fn record_batch_op_outcomes(
    workspace: &Path,
    outcomes: &[(String, String)],
) -> Result<(), String> {
    let ws_fp = compute_workspace_fingerprint(workspace);
    let mut mem = load_prune_memory(workspace);
    let now = now_secs();
    let mut changed = false;

    for (op, raw_out) in outcomes {
        if is_control_or_mutating_op(op) {
            continue;
        }
        let canon = canonical_op_key(op);
        let op_hash = sae::sc_sha256_str(&canon);
        let norm_out = strip_leading_idx(raw_out);
        let out_hash = sae::sc_sha256_str(&norm_out);

        let next_streak = match mem.get(&op_hash) {
            Some(prev) if prev.ws_fp == ws_fp && prev.out_hash == out_hash => prev.streak + 1,
            _ => 0,
        };
        mem.insert(
            op_hash.clone(),
            PruneMemoryEntry {
                op_hash,
                ws_fp: ws_fp.clone(),
                out_hash,
                streak: next_streak,
                last_ts: now,
                last_op: canon,
            },
        );
        changed = true;
    }

    if changed {
        save_prune_memory(workspace, &mem)?;
    }
    Ok(())
}

pub fn format_prune_status(workspace: &Path) -> String {
    let ws_fp = compute_workspace_fingerprint(workspace);
    let mem = load_prune_memory(workspace);
    let missions = load_or_seed_opt_missions(workspace);
    let pruned_m: Vec<&str> = missions
        .missions
        .iter()
        .filter(|m| m.status == "PRUNED")
        .map(|m| m.id.as_str())
        .collect();
    let saturated_ops: Vec<String> = mem
        .values()
        .filter(|e| e.ws_fp == ws_fp && e.streak >= 2)
        .map(|e| format!("{}({}x)", e.last_op, e.streak))
        .collect();
    format!(
        "ws_fp={}|tracked_ops={}|saturated_ops={}[{}]|pruned_missions={}[{}]",
        ws_fp,
        mem.len(),
        saturated_ops.len(),
        saturated_ops.join(","),
        pruned_m.len(),
        pruned_m.join(",")
    )
}

pub fn reset_prune_state(workspace: &Path) -> Result<(), String> {
    let p = workspace.join(BATCH_PRUNE_STATE_FILE);
    if p.exists() {
        fs::remove_file(&p).map_err(|e| format!("remove_prune_state:{}", e))?;
    }
    Ok(())
}

/// Returns `true` when a batch op queries or advances `sc_top_runs_deep_calc` subsystems.
pub fn is_deep_calc_related_op(op: &str) -> bool {
    let c = canonical_op_key(op);
    c.starts_with("u:deep(")
        || c.starts_with("u:results(")
        || c.starts_with("u:campaign(")
        || c.starts_with("u:journal(")
        || c.starts_with("u:eccentricity(")
        || c.starts_with("u:sweep(")
        || c.starts_with("u:plan(")
        || c.starts_with("u:scan(")
}

/// Returns `true` when an op explicitly targets the `deep calc.txt` log viewer/writer.
pub fn is_deep_log_only_op(op: &str) -> bool {
    let c = canonical_op_key(op);
    c.starts_with("u:deep(log")
}

/// Verifies feasibility (`HyperSAT` CDCL) and builds conflict-free execution waves (`ChromaSAT`)
/// over a candidate list of `sc_top_runs` batch ops under the given VRAM budget.
pub fn schedule_batch_symbolically(ops: &[String], vram_budget_mb: u32) -> SymbolicScheduleReport {
    let profiles: Vec<SymbolicBatchOp> = ops
        .iter()
        .enumerate()
        .map(|(i, op)| infer_symbolic_op_profile(op, is_mutating_op(op), 4.0 - (i as f64) * 0.05))
        .collect();
    verify_and_schedule_batch(&profiles, vram_budget_mb, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_sae_25_of_25_and_semantic_dedup_and_wave_schedule() {
        let dir = std::env::temp_dir().join(format!("stackc_pruner_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        let ws_fp = compute_workspace_fingerprint(&dir);
        let _ = fs::write(
            dir.join("DEEP_CALC_KB.txt"),
            format!("CYCLE|id=9|ws_fp={}\nSAE|sae=25/25|sai=25/25|rans=25/25\n", ws_fp),
        );
        let ops = vec![
            "A:audit(all)".to_string(),
            "Y:ecstatica(audit) hyperfocal architecture tspline".to_string(),
            "Y:ecstatica(audit) tspline architecture hyperfocal".to_string(),
        ];
        let a = assess_and_prune_ops(&dir, &ops);
        assert!(a.pruned_ops.iter().any(|(_, r)| r == "fresh_kb_covered:sae_clean"));
        let sched = schedule_batch_symbolically(&["U:scan(fast)".into(), "A:audit(all)".into()], 4800);
        assert!(sched.sat_final && sched.color_verified && sched.wave_count >= 1);
        let _ = fs::remove_dir_all(&dir);
    }
}

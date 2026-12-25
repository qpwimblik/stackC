//! Extracted CLI/Batch DSL handlers for `U:deep(...)` and `U:arch(...)` in `sc_top_runs`.
//!
//! Reduces monolith size in `src/bin/sc_top_runs.rs` while keeping exact output parity and
//! providing first-class architectural upgrade querying via `U:arch(...)` and `U:deep(arch)`.

use std::fs;
use std::path::PathBuf;

pub use crate::deep_cli_ai_ops::{
    dispatch_ai_op, dispatch_aisat_op, dispatch_egraph_op, dispatch_evolve_op, dispatch_foundry_op,
    dispatch_lm4_op, dispatch_memory_op, dispatch_work_brew_op,
};
use stackc_ai::deep_batch_pruner;
use stackc_ai::deep_calc;
use crate::deep_calc_tray;
use crate::deep_proof;
use stackc_ai::deep_docs_facade::{
    deep_checkpoint, deep_codebase_guide, deep_io::split_top_level_commas, deep_io,
    deep_log_pruner, deep_sota_research, deep_weekly_digest,
};
use stackc_ai::deep_facade::{
    deep_alpha_evolve, deep_arch_audit, deep_brains, deep_bug_hunt, deep_coworkers, deep_neural_pipe,
    deep_neural_quests, deep_opt_missions, deep_rolling_work, eccentricity_journal,
};
use stackc::engine_facade::ecstatica_engine::ParallelPool;
use stackc_ai::msop_planner::{self, ScFileMetrics};
use stackc::sae;

/// Dispatches top-level `U:arch(status|scan|monoliths|dups|graph|top=N)` commands.
pub fn dispatch_arch_op(idx: usize, inner: &str) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    let sub = if inner.is_empty() { "status" } else { inner.trim() };
    let sub_lower = sub.to_ascii_lowercase();

    if let Some(target) = sub.strip_prefix("affected=") {
        let tgt = target.trim();
        let (mods, filters) = deep_arch_audit::compute_affected_modules(&cfg.workspace, tgt);
        let cmd_args = if filters.is_empty() {
            String::new()
        } else {
            filters.join(" ")
        };
        return (
            false,
            format!(
                "{}|U|ARCH_AFFECTED|OK|target={}|count={}|mods=[{}]|cmd=cargo test --profile fast-rel --lib {}",
                idx,
                tgt,
                mods.len(),
                mods.join(","),
                cmd_args
            ),
        );
    }

    let limit = sub
        .split([',', ';'])
        .filter_map(|p| p.trim().split_once('='))
        .find(|(k, _)| matches!(k.trim().to_ascii_lowercase().as_str(), "top" | "n" | "limit"))
        .and_then(|(_, v)| v.trim().parse::<usize>().ok())
        .unwrap_or(10)
        .clamp(1, 40);

    let force_scan = sub_lower.starts_with("scan") || sub_lower.starts_with("audit");
    let mut st = deep_arch_audit::load_arch_audit_state(&cfg.workspace);
    let (new_open, newly_upgraded) = if force_scan || st.scans_total == 0 {
        match deep_arch_audit::run_codebase_arch_audit(&cfg.workspace, true) {
            Ok((fresh, no, nu)) => {
                st = fresh;
                (no, nu)
            }
            Err(e) => return (true, format!("{}|U|ARCH|ERR|{}", idx, e)),
        }
    } else {
        (0, 0)
    };

    let mut lines = vec![format!(
        "{}|U|ARCH|OK|{}|new_open={}|newly_upgraded={}|file={}",
        idx,
        deep_arch_audit::format_arch_audit_compact(&st),
        new_open,
        newly_upgraded,
        deep_arch_audit::ARCH_UPGRADES_FILE
    )];

    if sub_lower.starts_with("graph") {
        for hub in st.top_hubs.iter().take(limit) {
            lines.push(format!("{}|U|ARCH_HUB|{}", idx, hub));
        }
    }

    let filter_cat = if sub_lower.starts_with("monolith") {
        Some("arch_monolith_split")
    } else if sub_lower.starts_with("dup") {
        Some("arch_dup_boilerplate")
    } else if sub_lower.starts_with("graph") {
        Some("arch_coupling_hub")
    } else {
        None
    };

    let mut shown = 0usize;
    for item in st.findings.iter().filter(|f| f.status == "OPEN") {
        let keep = match filter_cat {
            Some("arch_coupling_hub") => {
                item.category == "arch_coupling_hub" || item.category == "arch_dep_cycle"
            }
            Some(c) => item.category == c,
            None => true,
        };
        if !keep {
            continue;
        }
        lines.push(format!(
            "{}|U|ARCH_ITEM|id={}|prio={}|cat={}|target={}|roi={:.2}|metric={}|blueprint={}|oracle={}",
            idx,
            item.id,
            item.priority,
            item.category,
            item.target,
            item.impact_roi,
            item.metric,
            item.blueprint,
            item.verify_oracle
        ));
        shown += 1;
        if shown >= limit {
            break;
        }
    }
    (false, lines.join("\n"))
}

fn dispatch_deep_missions_and_evolve(
    idx: usize,
    sub: &str,
    sub_lower: &str,
    cfg: &deep_calc::DeepCalcConfig,
    pool: &ParallelPool,
) -> Option<(bool, String)> {
    if let Some((_, rhs)) = sub
        .split_once([',', '='])
        .filter(|(lhs, _)| {
            matches!(
                lhs.trim().to_ascii_lowercase().as_str(),
                "assess_batch" | "prune_batch" | "assess"
            )
        })
    {
        let in_ops = deep_batch_pruner::split_inline_batch_arg(rhs.trim());
        let a = deep_batch_pruner::assess_and_prune_ops(&cfg.workspace, &in_ops);
        let mut lines = vec![format!(
            "{}|U|DEEP_ASSESS|OK|kb_cycle={}|kb_fresh={}|orig={}|kept={}|pruned={}|pruned_dsl={}",
            idx,
            a.kb_cycle,
            a.kb_fresh,
            a.original_count,
            a.kept_ops.len(),
            a.pruned_ops.len(),
            if a.pruned_dsl.is_empty() { "NONE" } else { a.pruned_dsl.as_str() }
        )];
        for v in &a.verdicts {
            lines.push(format!(
                "{}|U|DEEP_ASSESS_OP|verdict={}|reason={}|op={}",
                idx,
                if v.kept { "KEEP" } else { "PRUNE" },
                v.reason,
                v.op
            ));
        }
        return Some((false, lines.join("\n")));
    }

    if sub_lower == "prune_missions"
        || sub_lower.starts_with("prune_missions,")
        || sub_lower.starts_with("prune_missions=")
    {
        let is_dry = sub_lower.contains("dry");
        return Some(match deep_opt_missions::prune_stagnant_missions(&cfg.workspace, 120, is_dry) {
            Ok(rep) => {
                let pruned_list: Vec<String> = rep
                    .pruned_now
                    .iter()
                    .map(|(id, why)| format!("{}({})", id, why))
                    .collect();
                (
                    false,
                    format!(
                        "{}|U|DEEP_PRUNE_MISSIONS|OK|dry={}|checked={}|pruned_now={}|already_pruned={}|active={}|pruned=[{}]|active_ids=[{}]",
                        idx,
                        is_dry,
                        rep.checked,
                        rep.pruned_now.len(),
                        rep.already_pruned,
                        rep.active_ids.len(),
                        pruned_list.join(","),
                        rep.active_ids.join(",")
                    ),
                )
            }
            Err(e) => (true, format!("{}|U|DEEP_PRUNE_MISSIONS|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "unprune_missions"
        || sub_lower.starts_with("unprune_missions,")
        || sub_lower.starts_with("unprune_missions=")
    {
        let target = sub.split_once([',', '=']).map(|(_, v)| v.trim()).unwrap_or("all");
        return Some(match deep_opt_missions::unprune_missions(&cfg.workspace, target) {
            Ok(restored) => (
                false,
                format!(
                    "{}|U|DEEP_UNPRUNE_MISSIONS|OK|restored={}|ids=[{}]",
                    idx,
                    restored.len(),
                    restored.join(",")
                ),
            ),
            Err(e) => (true, format!("{}|U|DEEP_UNPRUNE_MISSIONS|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "prune_status" {
        let st = deep_batch_pruner::format_prune_status(&cfg.workspace);
        return Some((false, format!("{}|U|DEEP_PRUNE_STATUS|OK|{}", idx, st)));
    }

    if sub_lower == "prune_reset" {
        return Some(match deep_batch_pruner::reset_prune_state(&cfg.workspace) {
            Ok(()) => (false, format!("{}|U|DEEP_PRUNE_RESET|OK", idx)),
            Err(e) => (true, format!("{}|U|DEEP_PRUNE_RESET|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "ai_status" {
        let ai = deep_alpha_evolve::probe_desktop_ai();
        return Some((
            false,
            format!(
                "{}|U|DEEP_AI|OK|reachable={}|provider={}|endpoint={}|fast={}|heavy={}|rwkv={}|coop={}|models=[{}]|detail={}",
                idx,
                ai.reachable,
                ai.provider,
                ai.endpoint,
                ai.fast_model,
                ai.heavy_model,
                ai.rwkv_model.as_deref().unwrap_or("none"),
                ai.coop_active,
                ai.installed_models.join(","),
                ai.detail
            ),
        ));
    }

    if sub_lower == "evolve_status" || sub_lower == "alpha_evolve" || sub_lower == "alpha_evolve_status" {
        let st = deep_alpha_evolve::load_or_seed_alpha_evolve(&cfg.workspace);
        let mut lines = vec![format!(
            "{}|U|DEEP_EVOLVE|OK|{}|file={}",
            idx,
            deep_alpha_evolve::format_alpha_evolve_compact(&st),
            deep_alpha_evolve::ALPHA_EVOLVE_FILE
        )];
        for t in &st.tracks {
            lines.push(format!(
                "{}|U|DEEP_EVO_TRACK|id={}|domain={}|share={}%|week={}/{}({})|best={:.2}|proposals={}|gains={}|model={}",
                idx, t.id, t.domain, t.load_share_pct, t.runs_this_week, t.weekly_target_units, t.pace_label, t.best_score, t.proposals_saved, t.verified_gains, t.last_ai_model
            ));
        }
        return Some((false, lines.join("\n")));
    }

    if sub_lower == "evolve_demand" || sub_lower == "evolve_prune_dry" {
        return Some(dispatch_evolve_op(idx, "demand", pool));
    }
    if sub_lower == "evolve_prune" {
        return Some(dispatch_evolve_op(idx, "prune", pool));
    }
    if sub_lower == "evolve_unprune"
        || sub_lower.starts_with("evolve_unprune=")
        || sub_lower.starts_with("evolve_unprune,")
    {
        let rhs = sub.split_once(['=', ',']).map(|(_, v)| v.trim()).unwrap_or("all");
        return Some(dispatch_evolve_op(idx, &format!("unprune={}", rhs), pool));
    }

    if sub_lower == "evolve" || sub_lower.starts_with("evolve_track=") || sub_lower.starts_with("evolve_track,") {
        if std::env::var_os(deep_alpha_evolve::ALPHA_EVOLVE_SUBPROC_ENV).is_some() {
            return Some((true, format!("{}|U|DEEP_EVOLVE_STEP|ERR|recursive_alpha_evolve_blocked", idx)));
        }
        let forced = sub.split_once(['=', ',']).map(|(_, rhs)| rhs.trim()).filter(|s| !s.is_empty());
        return Some(match deep_alpha_evolve::run_alpha_evolve_step(&cfg.workspace, pool, forced, 2, true) {
            Ok((st, step)) => (
                false,
                format!(
                    "{}|U|DEEP_EVOLVE_STEP|OK|track={}|domain={}|score={:.2}|best={:.2}|delta={:+.2}|promoted={}|skipped_pruned={}|props_pruned={}|ai_used={}|model={}|safety_ok={}|sc_ops={}|sc_pruned={}|ai_tool_ops={}|pipe_q={}|verify_batch={}|proposal={}|{}",
                    idx, step.track_id, step.domain, step.new_score, step.best_score, step.delta_score, step.promoted,
                    step.skipped_demand_pruned, step.proposals_pruned, step.ai_used, step.ai_model, step.safety_ok,
                    step.sc_ops_run, step.sc_ops_pruned, step.ai_tool_ops_run, step.pipe_enqueued, step.sc_verify_batch,
                    step.proposal_path, deep_alpha_evolve::format_alpha_evolve_compact(&st)
                ),
            ),
            Err(e) => (true, format!("{}|U|DEEP_EVOLVE_STEP|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "evolve_roll" {
        if std::env::var_os(deep_alpha_evolve::ALPHA_EVOLVE_SUBPROC_ENV).is_some() {
            return Some((true, format!("{}|U|DEEP_EVOLVE_ROLL|ERR|recursive_alpha_evolve_blocked", idx)));
        }
        return Some(match deep_alpha_evolve::force_roll_alpha_evolve_week(&cfg.workspace) {
            Ok((wg, compact)) => (false, format!("{}|U|DEEP_EVOLVE_ROLL|OK|week={}|{}", idx, wg, compact)),
            Err(e) => (true, format!("{}|U|DEEP_EVOLVE_ROLL|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "rolling" || sub_lower == "roll_status" {
        let rs = deep_calc::format_rolling_status(&cfg.workspace);
        return Some((false, format!("{}|U|DEEP_ROLLING|OK|{}", idx, rs)));
    }

    if sub_lower == "arch" || sub_lower == "arch_status" || sub_lower == "arch_scan" || sub_lower == "arch_audit" {
        let arg = if sub_lower.contains("scan") || sub_lower.contains("audit") { "scan" } else { "status" };
        let (err, text) = dispatch_arch_op(idx, arg);
        let mapped = text
            .replacen("|U|ARCH|", "|U|DEEP_ARCH|", 1)
            .replace("|U|ARCH_ITEM|", "|U|DEEP_ARCH_ITEM|")
            .replace("|U|ARCH_HUB|", "|U|DEEP_ARCH_HUB|");
        return Some((err, mapped));
    }

    None
}

fn dispatch_deep_neural_and_pipe(
    idx: usize,
    sub: &str,
    sub_lower: &str,
    cfg: &deep_calc::DeepCalcConfig,
) -> Option<(bool, String)> {
    if sub_lower == "neural" || sub_lower == "neural_status" || sub_lower == "neural_sync" {
        return Some(match deep_neural_quests::sync_and_score_neural_quests(&cfg.workspace) {
            Ok(st) => {
                let summary = deep_neural_quests::format_neural_status(&st);
                let mut lines = vec![format!("{}|U|DEEP_NEURAL|OK|{}", idx, summary)];
                for q in &st.quests {
                    if q.verdict != "KEEP" || q.status == "PRUNED" {
                        lines.push(format!(
                            "{}|U|DEEP_NEURAL_Q|id={}|kind={}|status={}|p_red={:.3}|verdict={}|reason={}",
                            idx, q.id, q.kind, q.status, q.p_red, q.verdict, q.reason
                        ));
                    }
                }
                (false, lines.join("\n"))
            }
            Err(e) => (true, format!("{}|U|DEEP_NEURAL|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "neural_prune"
        || sub_lower.starts_with("neural_prune,")
        || sub_lower.starts_with("neural_prune=")
    {
        let is_dry = sub_lower.contains("dry");
        return Some(match deep_neural_quests::apply_neural_quest_pruning(&cfg.workspace, is_dry) {
            Ok(rep) => {
                let plist: Vec<String> = rep
                    .pruned_now
                    .iter()
                    .map(|(id, p, why)| format!("{}({:.2}:{})", id, p, why))
                    .collect();
                (
                    false,
                    format!(
                        "{}|U|DEEP_NEURAL_PRUNE|OK|dry={}|checked={}|pruned_now={}|already_pruned={}|active_opt={}|active_camp={}|pruned=[{}]|watch=[{}]",
                        idx, is_dry, rep.checked, rep.pruned_now.len(), rep.already_pruned, rep.active_opt, rep.active_camp,
                        plist.join(","), rep.watch_list.join(",")
                    ),
                )
            }
            Err(e) => (true, format!("{}|U|DEEP_NEURAL_PRUNE|ERR|{}", idx, e)),
        });
    }

    if sub_lower.starts_with("neural_keep,")
        || sub_lower.starts_with("neural_keep=")
        || sub_lower.starts_with("neural_train,")
        || sub_lower.starts_with("neural_train=")
    {
        let args: Vec<&str> = sub.split([',', '=']).map(str::trim).filter(|s| !s.is_empty()).collect();
        let is_keep = sub_lower.starts_with("neural_keep");
        if args.len() < 2 {
            return Some((true, format!("{}|U|DEEP_NEURAL_TRAIN|ERR|missing_quest_id", idx)));
        }
        let qid = args[1];
        let target = if is_keep { 0.0 } else { args.get(2).and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0) };
        return Some(match deep_neural_quests::train_quest_feedback(
            &cfg.workspace,
            qid,
            target,
            if is_keep { "user_keep" } else { "user_train" },
        ) {
            Ok(rep) => (
                false,
                format!(
                    "{}|U|DEEP_NEURAL_TRAIN|OK|id={}|target={:.1}|p_before={:.3}|p_after={:.3}|verdict={}|unpruned={}|updates={}",
                    idx, rep.id, rep.target, rep.p_before, rep.p_after, rep.verdict_after, rep.unpruned, rep.updates
                ),
            ),
            Err(e) => (true, format!("{}|U|DEEP_NEURAL_TRAIN|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "pipe" || sub_lower == "pipe_status" || sub_lower == "pipe_sync" {
        return Some(match deep_neural_pipe::sync_and_score_neural_pipe(&cfg.workspace) {
            Ok(st) => {
                let summary = deep_neural_pipe::format_pipe_status(&st);
                let mut lines = vec![format!("{}|U|DEEP_PIPE|OK|{}", idx, summary)];
                for t in st.tasks.iter().take(8) {
                    lines.push(format!(
                        "{}|U|DEEP_PIPE_T|id={}|src={}|sub={}|status={}|p_admit={:.3}|verdict={}|op={}|note={}",
                        idx, t.id, t.source, t.subsystem, t.status, t.p_admit, t.verdict, t.dsl_op, t.note
                    ));
                }
                (false, lines.join("\n"))
            }
            Err(e) => (true, format!("{}|U|DEEP_PIPE|ERR|{}", idx, e)),
        });
    }

    if sub_lower.starts_with("pipe_add,") || sub_lower.starts_with("pipe_add=") {
        let rhs = sub.split_once([',', '=']).map(|(_, r)| r).unwrap_or("");
        let parts = split_top_level_commas(rhs);
        if parts.len() < 2 {
            return Some((true, format!("{}|U|DEEP_PIPE_ADD|ERR|expected_sub_and_op", idx)));
        }
        let note = if parts.len() > 2 { parts[2..].join(",") } else { "user_pipe_request".to_string() };
        return Some(match deep_neural_pipe::enqueue_pipe_request(
            &cfg.workspace, "user_req", parts[0].as_str(), parts[1].as_str(), 3.5, &note,
        ) {
            Ok(t) => (
                false,
                format!(
                    "{}|U|DEEP_PIPE_ADD|OK|id={}|sub={}|mission={}|req_cnt={}|p_admit={:.3}|verdict={}|op={}",
                    idx, t.id, t.subsystem, t.mission_id, t.req_cnt, t.p_admit, t.verdict, t.dsl_op
                ),
            ),
            Err(e) => (true, format!("{}|U|DEEP_PIPE_ADD|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "pipe_next" || sub_lower.starts_with("pipe_next,") || sub_lower.starts_with("pipe_next=") {
        let lim = sub.split_once([',', '=']).and_then(|(_, r)| r.trim().parse::<usize>().ok()).unwrap_or(5);
        return Some(match deep_neural_pipe::select_next_pipe_tasks(&cfg.workspace, lim) {
            Ok((tasks, ready_dsl)) => {
                let mut lines = vec![format!(
                    "{}|U|DEEP_PIPE_NEXT|OK|count={}|ready_dsl={}",
                    idx, tasks.len(), if ready_dsl.is_empty() { "NONE" } else { ready_dsl.as_str() }
                )];
                for t in &tasks {
                    lines.push(format!(
                        "{}|U|DEEP_PIPE_PICK|id={}|sub={}|status={}|p_admit={:.3}|op={}",
                        idx, t.id, t.subsystem, t.status, t.p_admit, t.dsl_op
                    ));
                }
                (false, lines.join("\n"))
            }
            Err(e) => (true, format!("{}|U|DEEP_PIPE_NEXT|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "pipe_promote" || sub_lower.starts_with("pipe_promote,") || sub_lower.starts_with("pipe_promote=") {
        let lim = sub.split_once([',', '=']).and_then(|(_, r)| r.trim().parse::<usize>().ok()).unwrap_or(2);
        return Some(match deep_neural_pipe::promote_pipe_tasks(&cfg.workspace, lim) {
            Ok(rep) => {
                let plist: Vec<String> = rep.promoted.iter().map(|(id, sub_n, p)| format!("{}({}:{:.2})", id, sub_n, p)).collect();
                (
                    false,
                    format!(
                        "{}|U|DEEP_PIPE_PROMOTE|OK|promoted=[{}]|unpruned=[{}]|ready_dsl={}",
                        idx, plist.join(","), rep.unpruned_missions.join(","),
                        if rep.ready_dsl.is_empty() { "NONE" } else { rep.ready_dsl.as_str() }
                    ),
                )
            }
            Err(e) => (true, format!("{}|U|DEEP_PIPE_PROMOTE|ERR|{}", idx, e)),
        });
    }

    if sub_lower.starts_with("pipe_train,") || sub_lower.starts_with("pipe_train=") {
        let rhs = sub.split_once([',', '=']).map(|(_, r)| r).unwrap_or("");
        let parts = split_top_level_commas(rhs);
        if parts.is_empty() {
            return Some((true, format!("{}|U|DEEP_PIPE_TRAIN|ERR|missing_task_id", idx)));
        }
        let target = parts.get(1).and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0);
        let reason = if parts.len() > 2 { parts[2..].join(",") } else { "user_pipe_train".to_string() };
        return Some(match deep_neural_pipe::train_pipe_feedback(&cfg.workspace, parts[0].as_str(), target, &reason) {
            Ok(rep) => (
                false,
                format!(
                    "{}|U|DEEP_PIPE_TRAIN|OK|id={}|target={:.1}|p_before={:.3}|p_after={:.3}|verdict={}|updates={}",
                    idx, rep.id, rep.target, rep.p_before, rep.p_after, rep.verdict_after, rep.updates
                ),
            ),
            Err(e) => (true, format!("{}|U|DEEP_PIPE_TRAIN|ERR|{}", idx, e)),
        });
    }

    None
}

fn dispatch_deep_audits_brains_logs(
    idx: usize,
    sub: &str,
    sub_lower: &str,
    cfg: &deep_calc::DeepCalcConfig,
    pool: &ParallelPool,
) -> Option<(bool, String)> {
    if sub_lower == "bugs" || sub_lower == "bug_fixes" || sub_lower.starts_with("bugs,") || sub_lower.starts_with("bugs=") {
        let limit = sub.split_once([',', '=']).and_then(|(_, rhs)| rhs.trim().parse::<usize>().ok()).unwrap_or(8).clamp(1, 30);
        let mut st = deep_bug_hunt::load_bug_hunt_state(&cfg.workspace);
        if st.scans_total == 0 {
            if let Ok((fresh, _, _)) = deep_bug_hunt::run_codebase_bug_hunt(&cfg.workspace, pool, true) {
                st = fresh;
            }
        }
        let mut lines = vec![format!("{}|U|DEEP_BUGS|OK|{}|file={}", idx, deep_bug_hunt::format_bug_hunt_compact(&st), deep_bug_hunt::BUG_FIXES_FILE)];
        for f in st.findings.iter().filter(|x| x.status == "OPEN").take(limit) {
            lines.push(format!("{}|U|DEEP_BUG|id={}|sev={}|cat={}|loc={}:{}|symptom={}|fix={}|oracle={}", idx, f.id, f.severity, f.category, f.file, f.line, f.symptom, f.fix_proposal, f.verify_oracle));
        }
        return Some((false, lines.join("\n")));
    }

    if sub_lower == "bug_hunt" || sub_lower == "bugs_scan" || sub_lower.starts_with("bug_hunt,") || sub_lower.starts_with("bug_hunt=") {
        let limit = sub.split_once([',', '=']).and_then(|(_, rhs)| rhs.trim().parse::<usize>().ok()).unwrap_or(8).clamp(1, 30);
        return Some(match deep_bug_hunt::run_codebase_bug_hunt(&cfg.workspace, pool, true) {
            Ok((st, new_open, newly_fixed)) => {
                let mut lines = vec![format!(
                    "{}|U|DEEP_BUG_HUNT|OK|{}|new_open={}|newly_fixed={}|file={}",
                    idx, deep_bug_hunt::format_bug_hunt_compact(&st), new_open, newly_fixed, deep_bug_hunt::BUG_FIXES_FILE
                )];
                for f in st.findings.iter().filter(|x| x.status == "OPEN").take(limit) {
                    lines.push(format!("{}|U|DEEP_BUG|id={}|sev={}|cat={}|loc={}:{}|symptom={}|fix={}|oracle={}", idx, f.id, f.severity, f.category, f.file, f.line, f.symptom, f.fix_proposal, f.verify_oracle));
                }
                (false, lines.join("\n"))
            }
            Err(e) => (true, format!("{}|U|DEEP_BUG_HUNT|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "brains" || sub_lower == "brains_status" {
        let mut sum = deep_brains::read_brains_summary(&cfg.workspace);
        if !sum.exists {
            let _ = deep_brains::run_brains_cycle(&cfg.workspace, pool, 0);
            sum = deep_brains::read_brains_summary(&cfg.workspace);
        }
        let mut lines = vec![format!("{}|U|DEEP_BRAINS|OK|{}|file={}", idx, sum.compact_line, deep_brains::BRAINS_REPORT_FILE)];
        for (role, action, conf, val, dsl) in &sum.directives {
            lines.push(format!("{}|U|DEEP_BRAIN|role={}|action={}|conf={:.3}|val={:.3}|dsl={}", idx, role, action, conf, val, dsl));
        }
        return Some((false, lines.join("\n")));
    }

    if sub_lower == "brains_train" || sub_lower == "brains_evolve" {
        return Some(match deep_brains::run_brains_cycle(&cfg.workspace, pool, 0) {
            Ok(rep) => {
                let mut lines = vec![format!("{}|U|DEEP_BRAINS_EVOLVE|OK|{}|file={}", idx, deep_brains::format_brains_compact(&rep), deep_brains::BRAINS_REPORT_FILE)];
                for d in &rep.directives {
                    lines.push(format!("{}|U|DEEP_BRAIN|role={}|action={}|conf={:.3}|val={:.3}|dsl={}", idx, d.role.working_name(), d.action_name, d.confidence, d.expected_value, d.recommended_dsl));
                }
                (false, lines.join("\n"))
            }
            Err(e) => (true, format!("{}|U|DEEP_BRAINS_EVOLVE|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "brains_bench" {
        let b = deep_brains::benchmark_o1_and_16mb_brains(pool);
        return Some((
            false,
            format!(
                "{}|U|DEEP_BRAINS_BENCH|OK|bank_bytes={}|total_8brain_mb={:.2}|mat_bytes={}|sparse_infer_us={:.2}|full16mb_infer_us={:.2}|parity_diff={:.2e}|train_sps={:.0}|loss={:.4}->{:.4}|tl3_b={}|w158_ok={}|gpu={}",
                idx, b.bank_bytes_per_brain, b.total_8brain_mb, b.materialized_bytes, b.sparse_infer_us, b.full16mb_infer_us, b.parity_max_diff, b.train_samples_per_sec, b.loss_before, b.loss_after, b.w158_tl3_bytes, b.w158_parity_exact, b.gpu_active
            ),
        ));
    }

    if sub_lower == "coworkers" || sub_lower == "coworkers_status" {
        let mut sum = deep_coworkers::read_coworkers_summary(&cfg.workspace);
        if !sum.exists {
            let _ = deep_coworkers::run_coworkers_cycle(&cfg.workspace, pool, 0);
            sum = deep_coworkers::read_coworkers_summary(&cfg.workspace);
        }
        let mut lines = vec![format!(
            "{}|U|DEEP_COWORKERS32|OK|{}|file={}",
            idx, sum.compact_line, deep_coworkers::COWORKERS_REPORT_FILE
        )];
        for (role, action, conf, val, dsl, _rt, stage) in &sum.directives {
            lines.push(format!(
                "{}|U|COWORKER32_DIR|role={}|stage={}|action={}|conf={:.3}|val={:.3}|dsl={}",
                idx, role, stage, action, conf, val, dsl
            ));
        }
        return Some((false, lines.join("\n")));
    }

    if sub_lower == "coworkers_evolve" || sub_lower == "coworkers_train" {
        return Some(match deep_coworkers::run_coworkers_cycle(&cfg.workspace, pool, 0) {
            Ok(rep) => {
                let mut lines = vec![format!(
                    "{}|U|DEEP_COWORKERS32_EVOLVE|OK|{}|file={}",
                    idx,
                    deep_coworkers::format_coworkers_compact(&rep),
                    deep_coworkers::COWORKERS_REPORT_FILE
                )];
                for rr in &rep.role_reports {
                    lines.push(format!(
                        "{}|U|CW32_PAIR|role={}|gen={}|stage={}|glicko={:.1}|rd={:.1}|plast={:.2}|win={:.2}|distilled={}|tau={:.2}",
                        idx,
                        rr.role.active_name(),
                        rr.active_gen,
                        rr.active_stage,
                        rr.active_rating,
                        rr.active_rd,
                        rr.backend_plasticity,
                        rr.arena_win_rate,
                        rr.distilled,
                        rr.polyak_tau
                    ));
                }
                for d in &rep.directives {
                    lines.push(format!(
                        "{}|U|COWORKER32_DIR|role={}|stage={}|action={}|conf={:.3}|val={:.3}|dsl={}",
                        idx, d.role.active_name(), d.stage_label, d.action_name, d.confidence, d.expected_value, d.recommended_dsl
                    ));
                }
                (false, lines.join("\n"))
            }
            Err(e) => (true, format!("{}|U|DEEP_COWORKERS32_EVOLVE|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "coworkers_bench" {
        let b = deep_coworkers::benchmark_coworkers_32bit(pool);
        return Some((
            false,
            format!(
                "{}|U|DEEP_COWORKERS32_BENCH|OK|bank_bytes={}|total_4coworker_mb={:.2}|mat_bytes={}|sparse_infer_us={:.2}|full32mb_infer_us={:.2}|parity_diff={:.2e}|train_sps={:.0}|loss={:.4}->{:.4}|base_plast={:.2}|shift_plast={:.2}|shift_plasticity_ratio={:.2}x|lorentz8d_gain={:.4}x|tl3_b={}|w158_ok={}|gpu={}",
                idx, b.bank_bytes_per_worker, b.total_4worker_mb, b.materialized_bytes, b.sparse_infer_us, b.full32mb_infer_us, b.parity_max_diff, b.train_samples_per_sec, b.loss_before, b.loss_after, b.baseline_plasticity, b.shifted_plasticity, b.shift_plasticity_ratio, b.lorentz_cap_gain_8d, b.w158_tl3_bytes, b.w158_parity_exact, b.gpu_active
            ),
        ));
    }

    if sub_lower == "neuro_bench" || sub_lower == "neuro_audit" {
        let r = stackc_ai::deep_facade::deep_neural_pipe::benchmark_neuro_decision_math();
        let st = if r.all_ok { "OK" } else { "ERR" };
        return Some((!r.all_ok, format!("{}|U|DEEP_NEURO_BENCH|{}|{}", idx, st, r.summary)));
    }

    if sub_lower == "log" || sub_lower.starts_with("log,") || sub_lower.starts_with("log=") {
        let note_raw = sub.split_once([',', '=']).map(|(_, rhs)| rhs.trim()).filter(|s| !s.is_empty());
        let default_note;
        let note = match note_raw {
            Some(n) => n,
            None => {
                default_note = format!("milestone|{}", deep_calc::format_rolling_status(&cfg.workspace));
                default_note.as_str()
            }
        };
        return Some(match deep_batch_pruner::append_progress_log_entry(&cfg.workspace, "sc_top_runs", "MILESTONE", note) {
            Ok(entries) => (false, format!("{}|U|DEEP_LOG|OK|file=deep calc.txt|entries={}|note={}", idx, entries, note)),
            Err(e) => (true, format!("{}|U|DEEP_LOG|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "log_tail" || sub_lower.starts_with("log_tail,") || sub_lower.starts_with("log_tail=") {
        let limit = sub.split_once([',', '=']).and_then(|(_, rhs)| rhs.trim().parse::<usize>().ok()).unwrap_or(8).clamp(1, 30);
        let tail = deep_batch_pruner::read_progress_log_tail(&cfg.workspace, limit);
        let body = if tail.is_empty() { String::new() } else { format!("\n{}", tail.join("\n")) };
        return Some((false, format!("{}|U|DEEP_LOG_TAIL|OK|file=deep calc.txt|lines={}{}", idx, tail.len(), body)));
    }

    if sub_lower == "prune_logs" || sub_lower.starts_with("prune_logs,") || sub_lower == "log_prune_status" || sub_lower == "logs_status" {
        let dry_run = sub_lower == "log_prune_status" || sub_lower == "logs_status" || sub_lower.contains("dry");
        let rep = deep_log_pruner::prune_all_logs(&cfg.workspace, dry_run);
        let mut lines = vec![format!("{}|U|DEEP_LOG_PRUNE|OK|{}|{}", idx, deep_log_pruner::format_log_prune_compact(&rep), rep.summary_line)];
        for f in &rep.files {
            lines.push(format!(
                "{}|U|LOG_FILE|file={}|kind={}|exists={}|before_b={}|after_b={}|before_rec={}|after_rec={}|dropped={}|bursts={}|pruned={}",
                idx, f.file, f.kind, f.exists, f.before_bytes, f.after_bytes, f.before_records, f.after_records, f.dropped_records, f.collapsed_bursts, f.pruned
            ));
        }
        return Some((false, lines.join("\n")));
    }

    None
}

fn dispatch_deep_work_and_docs(
    idx: usize,
    sub: &str,
    sub_lower: &str,
    cfg: &deep_calc::DeepCalcConfig,
) -> Option<(bool, String)> {
    if sub_lower == "work" || sub_lower == "work_status" || sub_lower == "rolling_work" {
        let st = deep_rolling_work::load_or_seed_rolling_work(&cfg.workspace);
        let mut lines = vec![format!("{}|U|DEEP_WORK|OK|file={}|{}", idx, deep_rolling_work::ROLLING_WORK_FILE, deep_rolling_work::format_rolling_work_compact(&st))];
        for it in &st.items {
            lines.push(format!(
                "{}|U|WORK_ITEM|id={}|kind={}|enabled={}|prio={}|cad_cyc={}|cad_s={}|win_h={:.1}|units={}|gen={}|runs_ep={}/{}|tot_runs={}|rolls={}|status={}|params={}",
                idx, it.id, it.kind, it.enabled, it.priority, it.cadence_cycles, it.cadence_secs, (it.roll_window_secs as f64) / 3600.0,
                it.units_per_run, it.epoch_gen, it.runs_in_epoch, it.target_runs_per_epoch, it.total_runs, it.total_rolls, it.last_status, it.params
            ));
        }
        return Some((false, lines.join("\n")));
    }

    if sub_lower.starts_with("work_update,") || sub_lower.starts_with("work_update=") {
        let rest = sub.split_once([',', '=']).map(|x| x.1.trim()).unwrap_or("");
        let parts = split_top_level_commas(rest);
        if parts.len() < 2 {
            return Some((true, format!("{}|U|DEEP_WORK|ERR|expected work_update,<id>,<k=v,...>", idx)));
        }
        let kv_spec = parts[1..].join(",");
        return Some(match deep_rolling_work::update_work_item_kv(&cfg.workspace, &parts[0], &kv_spec) {
            Ok(it) => (
                false,
                format!(
                    "{}|U|DEEP_WORK|OK|action=work_update|id={}|enabled={}|prio={}|cad_cyc={}|cad_s={}|win_h={:.1}|units={}|params={}",
                    idx, it.id, it.enabled, it.priority, it.cadence_cycles, it.cadence_secs, (it.roll_window_secs as f64) / 3600.0, it.units_per_run, it.params
                ),
            ),
            Err(e) => (true, format!("{}|U|DEEP_WORK|ERR|{}", idx, e)),
        });
    }

    if sub_lower.starts_with("work_add,") || sub_lower.starts_with("work_add=") {
        let rest = sub.split_once([',', '=']).map(|x| x.1.trim()).unwrap_or("");
        let parts = split_top_level_commas(rest);
        if parts.len() < 2 {
            return Some((true, format!("{}|U|DEEP_WORK|ERR|expected work_add,<id>,<dsl>,[k=v,...]", idx)));
        }
        let kv_spec = if parts.len() > 2 { parts[2..].join(",") } else { String::new() };
        return Some(match deep_rolling_work::add_or_upsert_custom_work(&cfg.workspace, &parts[0], &parts[1], &kv_spec) {
            Ok(it) => (
                false,
                format!(
                    "{}|U|DEEP_WORK|OK|action=work_add|id={}|kind={}|enabled={}|cad_cyc={}|win_h={:.1}|params={}",
                    idx, it.id, it.kind, it.enabled, it.cadence_cycles, (it.roll_window_secs as f64) / 3600.0, it.params
                ),
            ),
            Err(e) => (true, format!("{}|U|DEEP_WORK|ERR|{}", idx, e)),
        });
    }

    if sub_lower.starts_with("work_pause,") || sub_lower.starts_with("work_pause=")
        || sub_lower.starts_with("work_resume,") || sub_lower.starts_with("work_resume=")
    {
        let enable = sub_lower.starts_with("work_resume");
        let id = sub.split_once([',', '=']).map(|x| x.1.trim()).unwrap_or("");
        return Some(match deep_rolling_work::set_work_enabled(&cfg.workspace, id, enable) {
            Ok(it) => (
                false,
                format!("{}|U|DEEP_WORK|OK|action={}|id={}|enabled={}", idx, if enable { "work_resume" } else { "work_pause" }, it.id, it.enabled),
            ),
            Err(e) => (true, format!("{}|U|DEEP_WORK|ERR|{}", idx, e)),
        });
    }

    if sub_lower.starts_with("work_remove,") || sub_lower.starts_with("work_remove=") {
        let id = sub.split_once([',', '=']).map(|x| x.1.trim()).unwrap_or("");
        return Some(match deep_rolling_work::remove_work_item(&cfg.workspace, id) {
            Ok(msg) => (false, format!("{}|U|DEEP_WORK|OK|action=work_remove|result={}", idx, msg)),
            Err(e) => (true, format!("{}|U|DEEP_WORK|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "work_roll" || sub_lower.starts_with("work_roll,") || sub_lower.starts_with("work_roll=") {
        let target = sub.split_once([',', '=']).map(|x| x.1.trim()).filter(|s| !s.is_empty()).unwrap_or("all");
        return Some(match deep_rolling_work::roll_work_now(&cfg.workspace, target) {
            Ok((rolled, compact)) => (false, format!("{}|U|DEEP_WORK|OK|action=work_roll|target={}|rolled={}|{}", idx, target, rolled, compact)),
            Err(e) => (true, format!("{}|U|DEEP_WORK|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "work_reset" {
        return Some(match deep_rolling_work::reset_rolling_work(&cfg.workspace) {
            Ok(st) => (false, format!("{}|U|DEEP_WORK|OK|action=work_reset|{}", idx, deep_rolling_work::format_rolling_work_compact(&st))),
            Err(e) => (true, format!("{}|U|DEEP_WORK|ERR|{}", idx, e)),
        });
    }

    if sub_lower == "chores" || sub_lower == "daily_chores" || sub_lower == "chores_refresh" || sub_lower.starts_with("chores,") || sub_lower.starts_with("chores=") {
        let force = sub_lower.contains("refresh") || sub_lower.contains("now");
        let use_llm = force || !cfg.workspace.join(deep_calc::daily_chores::DAILY_CHORES_FILE).is_file();
        let st = deep_calc::daily_chores::ensure_daily_chores(&cfg.workspace, deep_io::now_secs(), use_llm, force);
        let mut lines = vec![format!(
            "{}|U|DEEP_CHORES|OK|{}|file={}",
            idx,
            deep_calc::daily_chores::format_daily_chores_compact(&st),
            deep_calc::daily_chores::DAILY_CHORES_FILE
        )];
        for ch in &st.chores {
            lines.push(format!(
                "{}|U|CHORE_ITEM|id={}|done={}|cat={}|prio={}|title={}|prompt={}",
                idx, ch.id, ch.done, ch.category, ch.priority, ch.title, ch.prompt
            ));
        }
        return Some((false, lines.join("\n")));
    }

    if sub_lower == "sota" || sub_lower == "sota_research" || sub_lower.starts_with("sota,") || sub_lower.starts_with("sota=") {
        let force = sub_lower.contains("refresh") || sub_lower.contains("now");
        let sum = if force {
            match deep_sota_research::run_daily_sota_research(&cfg.workspace, None, deep_io::now_secs(), cfg.daily_research_enabled, true, true) {
                Ok((s, _)) => s,
                Err(e) => return Some((true, format!("{}|U|DEEP_SOTA|ERR|{}", idx, e))),
            }
        } else {
            deep_sota_research::read_sota_research_summary(&cfg.workspace)
        };
        return Some((
            false,
            format!(
                "{}|U|DEEP_SOTA|OK|{}|guidance={}|file={}|sae_lib={}",
                idx, deep_sota_research::format_sota_research_compact(&sum), sum.latest_guidance, deep_sota_research::SOTA_RESEARCH_LOG_FILE,
                if sum.sae_lib_path.is_empty() { "none" } else { sum.sae_lib_path.as_str() }
            ),
        ));
    }

    if sub_lower == "guide" || sub_lower == "codebase_guide" || sub_lower.starts_with("guide,") || sub_lower.starts_with("guide=") {
        let force = sub_lower.contains("refresh") || sub_lower.contains("now");
        let ws_file = cfg.workspace.join(deep_codebase_guide::CODEBASE_GUIDE_FILE);
        let sum = if force || !ws_file.is_file() {
            match deep_codebase_guide::refresh_codebase_guide_now(&cfg.workspace, None) {
                Ok(s) => s,
                Err(e) => return Some((true, format!("{}|U|DEEP_GUIDE|ERR|{}", idx, e))),
            }
        } else {
            deep_codebase_guide::read_codebase_guide_summary(&cfg.workspace)
        };
        return Some((
            false,
            format!(
                "{}|U|DEEP_GUIDE|OK|{}|headline={}|file={}|sae_lib={}",
                idx, deep_codebase_guide::format_codebase_guide_compact(&sum), sum.headline, deep_codebase_guide::CODEBASE_GUIDE_FILE,
                if sum.sae_lib_path.is_empty() { "none" } else { sum.sae_lib_path.as_str() }
            ),
        ));
    }

    if sub_lower == "checkpoint" || sub_lower == "ckpt" {
        let ckpt = deep_checkpoint::load_checkpoint(&cfg.workspace);
        return Some((false, format!("{}|U|DEEP_CHECKPOINT|OK|{}|used_backup={}", idx, deep_checkpoint::format_checkpoint_compact(&ckpt), ckpt.used_backup)));
    }

    if sub_lower == "weekly" || sub_lower == "weekly_digest" || sub_lower == "weekly_update" || sub_lower.starts_with("weekly,") || sub_lower.starts_with("weekly=") {
        let force_refresh = sub_lower.contains("refresh") || sub_lower.contains("now");
        let ws_file = cfg.workspace.join(deep_weekly_digest::WEEKLY_UPDATE_FILE);
        let sum = if force_refresh || !ws_file.is_file() {
            match deep_weekly_digest::refresh_weekly_digest_now(&cfg.workspace, None) {
                Ok(s) => s,
                Err(e) => return Some((true, format!("{}|U|DEEP_WEEKLY|ERR|{}", idx, e))),
            }
        } else {
            deep_weekly_digest::read_weekly_digest_summary(&cfg.workspace)
        };
        let mut lines = vec![format!(
            "{}|U|DEEP_WEEKLY|OK|{}|headline={}|file={}|sae_lib={}",
            idx, deep_weekly_digest::format_weekly_digest_compact(&sum), sum.headline, deep_weekly_digest::WEEKLY_UPDATE_FILE,
            if sum.sae_lib_path.is_empty() { "none" } else { sum.sae_lib_path.as_str() }
        )];
        if let Some(txt) = deep_io::read_text_lossy(&ws_file) {
            for pl in txt.lines().take(18) {
                lines.push(format!("{}|U|WEEKLY_LINE|{}", idx, pl));
            }
        }
        return Some((false, lines.join("\n")));
    }

    None
}

/// Dispatches `U:deep(...)` subcommands cleanly outside `src/bin/sc_top_runs.rs`.
pub fn dispatch_deep_op(
    idx: usize,
    inner: &str,
    pool: &ParallelPool,
    sc_entries: Option<&[ScFileMetrics]>,
) -> (bool, String) {
    let sub = if inner.is_empty() { "status" } else { inner.trim() };
    let sub_lower = sub.to_ascii_lowercase();
    let cfg = deep_calc::load_config(None);

    if let Some(res) = dispatch_deep_missions_and_evolve(idx, sub, &sub_lower, &cfg, pool) {
        return res;
    }
    if let Some(res) = dispatch_deep_neural_and_pipe(idx, sub, &sub_lower, &cfg) {
        return res;
    }
    if let Some(res) = dispatch_deep_audits_brains_logs(idx, sub, &sub_lower, &cfg, pool) {
        return res;
    }
    if let Some(res) = dispatch_deep_work_and_docs(idx, sub, &sub_lower, &cfg) {
        return res;
    }

    match sub_lower.as_str() {
        "run" | "cycle" => match deep_calc::run_deep_cycle(&cfg, false) {
            Ok(rep) => (
                false,
                format!(
                    "{}|U|DEEP|OK|action=run|cycle={}|status={}|elapsed_ms={:.1}|threads={}|msop_health={}|kb={}",
                    idx,
                    rep.cycle_id,
                    rep.status,
                    rep.elapsed_ms,
                    rep.hw.target_threads,
                    rep.msop_health,
                    cfg.kb_path.display()
                ),
            ),
            Err(e) => (true, format!("{}|U|DEEP|ERR|{}", idx, e)),
        },
        "plan" => {
            let kb = deep_calc::read_deep_calc_kb(&cfg);
            if kb.exists && !kb.plan_lines.is_empty() {
                let out = format!(
                    "{}|U|DEEP|OK|action=plan|cycle={}|age_s={}|items={}\n{}",
                    idx,
                    kb.cycle_id,
                    kb.age_secs,
                    kb.plan_lines.len(),
                    kb.plan_lines
                        .iter()
                        .map(|l| format!("{}|U|DEEP_PLAN|{}", idx, l))
                        .collect::<Vec<_>>()
                        .join("\n")
                );
                (false, out)
            } else {
                let snap = msop_planner::run_msop_scan(pool, true, None, sc_entries);
                let items = msop_planner::generate_opt_plan(&snap, 6, "all");
                (false, msop_planner::format_plan_output(&items, "all", idx))
            }
        }
        "proof" | "verify" => {
            let rep = deep_proof::run_deep_calc_proof(&cfg, &cfg.update_source);
            let tag = if rep.passed == rep.total { "OK" } else { "WARN" };
            let mut lines = vec![format!(
                "{}|U|DEEP_PROOF|{}|{}|file={}|sae_lib={}",
                idx,
                tag,
                deep_proof::format_proof_compact(&rep),
                rep.ledger_path,
                if rep.sae_lib_path.is_empty() { "none" } else { rep.sae_lib_path.as_str() }
            )];
            for g in &rep.gates {
                lines.push(format!(
                    "{}|U|PROOF_GATE|id={}|pass={}|detail={}",
                    idx, g.id, g.passed, g.detail
                ));
            }
            (rep.passed < rep.total, lines.join("\n"))
        }
        "start" | "start_daemon" | "restart" | "restart_daemon" => {
            let restart = sub_lower.starts_with("restart");
            match deep_calc::start_or_restart_installed_daemon(&cfg, &cfg.update_source, restart) {
                Ok((started, pid, target)) => (
                    false,
                    format!(
                        "{}|U|DEEP_START|OK|started={}|pid={}|running={}|exe={}",
                        idx,
                        started,
                        pid,
                        deep_calc::is_daemon_running(),
                        target.display()
                    ),
                ),
                Err(e) => (true, format!("{}|U|DEEP_START|ERR|{}", idx, e)),
            }
        }
        "apply_update" | "update" => {
            let target_exe = deep_calc::resolve_installed_daemon_exe(&cfg, &cfg.update_source);
            let updating_installed = target_exe != cfg.update_source;
            let was_running = deep_calc::is_daemon_running();
            if updating_installed || was_running {
                let _ = deep_calc::stop_running_daemon_cleanly(&cfg, Some(&target_exe), 35);
            }
            let restart = was_running || updating_installed;
            match deep_calc::apply_update_atomic(&target_exe, &cfg.update_source, restart, None) {
                Ok((updated, sha)) => (
                    false,
                    format!(
                        "{}|U|DEEP_UPDATE|OK|updated={}|restarted={}|target={}|sha256={}",
                        idx,
                        updated,
                        updated && restart,
                        target_exe.display(),
                        sha
                    ),
                ),
                Err(e) => (true, format!("{}|U|DEEP_UPDATE|ERR|{}", idx, e)),
            }
        }
        "verify_msi" | "msi" => {
            let msi_p = cfg.workspace.join("installer").join("sc_top_runs_deep_calc.msi");
            if !msi_p.is_file() {
                (
                    false,
                    format!(
                        "{}|U|DEEP|WARN|action=verify_msi|present=N|path={}",
                        idx,
                        msi_p.display()
                    ),
                )
            } else {
                let bytes = fs::read(&msi_p).unwrap_or_default();
                let ole_magic = bytes.len() >= 4096
                    && bytes[..8] == [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];
                let sha = sae::sc_sha256_file(&msi_p.to_string_lossy());
                (
                    !ole_magic,
                    format!(
                        "{}|U|DEEP|{}|action=verify_msi|present=Y|bytes={}|ole_magic={}|sha256={}|path={}",
                        idx,
                        if ole_magic { "OK" } else { "ERR" },
                        bytes.len(),
                        ole_magic,
                        sha,
                        msi_p.display()
                    ),
                )
            }
        }
        _ => {
            let hw = deep_calc::probe_hardware(cfg.ac_threads_pct, cfg.battery_threads_pct);
            let cur_deep = cfg.update_source.clone();
            let installed_dir = std::env::var_os("LOCALAPPDATA")
                .map(PathBuf::from)
                .map(|d| d.join("Programs").join("sc_top_runs_deep_calc"))
                .filter(|p| p.join("sc_top_runs_deep_calc.exe").is_file());
            let installed_deep = installed_dir
                .as_ref()
                .map(|d| d.join("sc_top_runs_deep_calc.exe"))
                .unwrap_or(cur_deep);
            let tray_dir = installed_dir.as_deref().unwrap_or(&cfg.install_dir);
            let tray_active = deep_calc_tray::is_tray_active(tray_dir);
            let upd = deep_calc::check_update(&installed_deep, &cfg.update_source);
            let kb = deep_calc::read_deep_calc_kb(&cfg);
            let msi_ok = cfg.workspace.join("installer").join("sc_top_runs_deep_calc.msi").is_file();
            let camp = eccentricity_journal::load_or_seed_campaign(&cfg.workspace);
            let camp_str = eccentricity_journal::format_campaign_compact(&camp);
            let jrn = eccentricity_journal::read_journal_summary(&cfg.workspace);
            let om = deep_opt_missions::load_or_seed_opt_missions(&cfg.workspace);
            let om_tot: usize = om.missions.iter().map(|m| m.units_total).sum();
            let om_done: usize = om.missions.iter().map(|m| m.units_done).sum();
            let om_pct = if om_tot > 0 { (om_done as f64) * 100.0 / (om_tot as f64) } else { 100.0 };
            let om_rem_d = 21.0 * (1.0 - (om_pct / 100.0)).max(0.0);
            let gr_sum = deep_opt_missions::read_good_results_summary(&cfg.workspace);
            let bug_sum = deep_bug_hunt::read_bug_hunt_summary(&cfg.workspace);
            let arch_sum = deep_arch_audit::read_arch_audit_summary(&cfg.workspace);
            let br_sum = deep_brains::read_brains_summary(&cfg.workspace);
            let rw_sum = deep_rolling_work::read_rolling_work_summary(&cfg.workspace);
            let tk_st = deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::load_or_default_takeover_readiness(&cfg.workspace);
            (
                false,
                format!(
                    "{}|U|DEEP|OK|kb={}|cycle={}|status={}|age_s={}|daemon={}|tray={}|update={}|msi={}|power={}|cpus={}|target_threads={}|journal=#{}|good_results={}({}NEW)|bugs={}(C{}/H{})|arch={}/100({}P01)|brains=8x16MB(gen={},elo={:.1})|work=rev{}/g{}({}/{})|opt3w={:.2}%({:.1}d)|campaign={}|msop={}|aisat={}|inkling_takeover={}",
                    idx,
                    kb.exists,
                    kb.cycle_id,
                    kb.status,
                    kb.age_secs,
                    if deep_calc::is_daemon_running() { "RUNNING" } else { "STOPPED" },
                    if tray_active { "ACTIVE" } else { "INACTIVE" },
                    upd.reason,
                    if msi_ok { "PRESENT" } else { "MISSING" },
                    if hw.on_ac_power { "AC" } else { "BATTERY" },
                    hw.logical_cpus,
                    hw.target_threads,
                    jrn.entries,
                    gr_sum.total,
                    gr_sum.new_count,
                    bug_sum.open_total,
                    bug_sum.open_critical,
                    bug_sum.open_high,
                    arch_sum.arch_health,
                    arch_sum.open_p0 + arch_sum.open_p1,
                    br_sum.gens,
                    br_sum.elo,
                    rw_sum.spec_rev,
                    rw_sum.epoch_gen,
                    rw_sum.enabled_count,
                    rw_sum.total_count,
                    om_pct,
                    om_rem_d,
                    camp_str.replace('|', ";"),
                    if kb.msop_line.is_empty() { "none" } else { kb.msop_line.as_str() },
                    deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_aisat_encoder::read_aisat_summary(&cfg.workspace).compact_line,
                    deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::format_takeover_badge(&tk_st)
                ),
            )
        }
    }
}

/// Dispatches first-class `U:hw(status|audit|bench)` CPU topology, SIMD & NVIDIA GPU probes.
pub fn dispatch_hw_op(idx: usize, inner: &str) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    let hw = deep_calc::probe_hardware_adaptive(&cfg);
    let sub = inner.trim().to_ascii_lowercase();
    if sub == "bench" {
        let (simd_gf, scalar_gf, speedup, diff) =
            deep_calc::benchmark_simd_dot_vs_scalar(256, 200_000);
        let p_thr = hw.p_core_threads.max(1);
        let full_thr = hw.logical_cpus.max(1);
        let p_pool = ParallelPool::new_with_affinity(Some(p_thr), hw.p_core_mask);
        let all_pool = ParallelPool::new(Some(full_thr));
        let a = vec![0.37_f32; 256];
        let b = vec![0.63_f32; 256];

        let t0 = std::time::Instant::now();
        let sum_p = std::sync::atomic::AtomicU64::new(0);
        p_pool.par_for(4096, 64, |s, e| {
            let mut acc = 0.0_f32;
            for _ in s..e {
                acc += deep_calc::simd_dot_f32(&a, &b);
            }
            sum_p.fetch_add(acc.to_bits() as u64, std::sync::atomic::Ordering::Relaxed);
        });
        let p_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        all_pool.par_for(4096, 64, |s, e| {
            let mut acc = 0.0_f32;
            for _ in s..e {
                acc += deep_calc::simd_dot_f32(&a, &b);
            }
            sum_p.fetch_add(acc.to_bits() as u64, std::sync::atomic::Ordering::Relaxed);
        });
        let all_ms = t1.elapsed().as_secs_f64() * 1000.0;

        return (
            false,
            format!(
                "{}|U|HW_BENCH|OK|simd_gflops={:.2}|scalar_gflops={:.2}|simd_speedup={:.2}x|parity_diff={:.2e}|pcore_pool({}T,mask=0x{:x})={:.2}ms|full_pool({}T)={:.2}ms|simd_isa={}|gpu={}",
                idx,
                simd_gf,
                scalar_gf,
                speedup,
                diff,
                p_thr,
                hw.p_core_mask,
                p_ms,
                full_thr,
                all_ms,
                hw.simd_isa,
                hw.gpu.nvidia_state
            ),
        );
    }

    let compact = deep_calc::format_hw_audit_compact(&hw);
    let advice = if hw.gpu.cuda_ready {
        format!(
            "CUDA_ACTIVE on {} ({}, {} SMs, free={}/{}MB, temp={}C, util={}%): Optimus + Ollama num_gpu=99 active",
            hw.gpu.nvidia_name,
            hw.gpu.nvidia_sm,
            hw.gpu.nvidia_sm_count,
            hw.gpu.nvidia_vram_free_mb,
            hw.gpu.nvidia_vram_total_mb,
            hw.gpu.nvidia_temp_c,
            hw.gpu.nvidia_util_pct
        )
    } else if hw.gpu.nvidia_detected {
        format!(
            "{} ({}MB VRAM, driver {}) is SLEEPING_OR_DISABLED in Windows PnP; activate discrete GPU mode in OEM/BIOS/Windows to enable CUDA num_gpu=99 (running P-core pinned AVX2+FMA now)",
            hw.gpu.nvidia_name,
            hw.gpu.nvidia_vram_total_mb,
            hw.gpu.nvidia_driver
        )
    } else {
        "No NVIDIA GPU detected; running P-core pinned AVX2+FMA CPU compute".to_string()
    };
    let line0 = format!(
        "{}|U|HW|OK|{}|ac={}|busy={:.1}%|target_t={}|p_mask=0x{:x}|gpu_hint={}",
        idx,
        compact,
        hw.on_ac_power,
        hw.cpu_busy_pct,
        hw.target_threads,
        hw.p_core_mask,
        deep_calc::format_gpu_wake_hint(&hw.gpu)
    );
    let line1 = format!("{}|U|HW_OPT|{}", idx, advice);
    (false, format!("{}\n{}", line0, line1))
}


/// Dispatches `U:eccentricity(...)` (cross-domain eccentricity & tension audit).
pub fn dispatch_eccentricity_op(idx: usize, inner: &str) -> (bool, String) {
    let mut top_n = 8usize;
    for part in inner.split([',', ';']) {
        let pt = part.trim();
        if let Some((k, v)) = pt.split_once('=') {
            if matches!(k.trim().to_ascii_lowercase().as_str(), "top" | "n" | "limit") {
                if let Ok(n) = v.trim().parse::<usize>() {
                    top_n = n.clamp(1, 25);
                }
            }
        } else if let Ok(n) = pt.parse::<usize>() {
            top_n = n.clamp(1, 25);
        }
    }
    let cfg = deep_calc::load_config(None);
    let rep = eccentricity_journal::explore_eccentricities(&cfg.workspace);
    (false, eccentricity_journal::format_eccentricity_lines(&rep, top_n, idx))
}

/// Dispatches `U:journal(status|update|tail=N|note=...|upgrade=...)`.
pub fn dispatch_journal_op(idx: usize, inner: &str) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    let mut action = "status".to_string();
    let mut note = String::new();
    let mut tail_n = 5usize;
    let mut upgrades: Vec<String> = Vec::new();
    for part in inner.split([',', ';']) {
        let pt = part.trim();
        if pt.is_empty() {
            continue;
        }
        if let Some((k, v)) = pt.split_once('=') {
            match k.trim().to_ascii_lowercase().as_str() {
                "note" => note = v.trim().trim_matches('"').to_string(),
                "upgrade" | "upg" => upgrades.push(v.trim().trim_matches('"').to_string()),
                "tail" | "n" => {
                    action = "tail".into();
                    if let Ok(n) = v.trim().parse::<usize>() {
                        tail_n = n.clamp(1, 25);
                    }
                }
                _ => {}
            }
        } else {
            action = pt.to_ascii_lowercase();
        }
    }
    match action.as_str() {
        "update" | "record" | "append" => {
            let rep = eccentricity_journal::explore_eccentricities(&cfg.workspace);
            match eccentricity_journal::append_journal_entry(
                &cfg.workspace,
                &rep,
                "sc_top_runs",
                &note,
                &upgrades,
            ) {
                Ok((entry_id, d_ecc, d_aln)) => {
                    let jsum = eccentricity_journal::read_journal_summary(&cfg.workspace);
                    (
                        false,
                        format!(
                            "{}|U|JOURNAL|OK|action=update|entry=#{}|creations={}|notes={}|mean_ecc={:.2}|delta_ecc={:+.2}|phil_align={:.1}|delta_align={:+.2}|trend={}|path={}",
                            idx,
                            entry_id,
                            rep.creations_scanned,
                            rep.threads.neural_notes,
                            rep.mean_eccentricity,
                            d_ecc,
                            rep.philosophy_alignment,
                            d_aln,
                            jsum.trend,
                            jsum.path
                        ),
                    )
                }
                Err(e) => (true, format!("{}|U|JOURNAL|ERR|{}", idx, e)),
            }
        }
        "tail" => {
            let hdrs = eccentricity_journal::tail_journal_headers(&cfg.workspace, tail_n);
            let body = if hdrs.is_empty() {
                format!("{}|U|JOURNAL|OK|action=tail|entries=0", idx)
            } else {
                let mut lines = vec![format!("{}|U|JOURNAL|OK|action=tail|count={}", idx, hdrs.len())];
                for h in hdrs {
                    lines.push(format!("{}|U|JOURNAL_ENTRY|{}", idx, h));
                }
                lines.join("\n")
            };
            (false, body)
        }
        _ => {
            let jsum = eccentricity_journal::read_journal_summary(&cfg.workspace);
            (
                false,
                format!(
                    "{}|U|JOURNAL|OK|exists={}|entries={}|mean_ecc={:.2}|phil_align={:.1}|trend={}|last_trigger={}|path={}",
                    idx,
                    jsum.exists,
                    jsum.entries,
                    jsum.last_mean_ecc,
                    jsum.last_phil_align,
                    jsum.trend,
                    jsum.last_trigger,
                    jsum.path
                ),
            )
        }
    }
}

/// Dispatches `U:campaign(status|seed|reset|step=N|findings=N)`.
pub fn dispatch_campaign_op(idx: usize, inner: &str, pool: &ParallelPool) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    let mut action = "status".to_string();
    let mut steps = 1usize;
    let mut f_limit = 12usize;
    for part in inner.split([',', ';']) {
        let pt = part.trim();
        if pt.is_empty() {
            continue;
        }
        if let Some((k, v)) = pt.split_once('=') {
            match k.trim().to_ascii_lowercase().as_str() {
                "step" | "steps" => {
                    action = "step".into();
                    if let Ok(n) = v.trim().parse::<usize>() {
                        steps = n.clamp(1, 50);
                    }
                }
                "findings" | "n" => {
                    action = "findings".into();
                    if let Ok(n) = v.trim().parse::<usize>() {
                        f_limit = n.clamp(1, 40);
                    }
                }
                _ => {}
            }
        } else {
            action = pt.to_ascii_lowercase();
        }
    }
    match action.as_str() {
        "seed" | "init" | "reset" => {
            let reset = action == "reset";
            match eccentricity_journal::seed_campaign(&cfg.workspace, reset) {
                Ok(st) => (
                    false,
                    format!(
                        "{}|U|CAMPAIGN|OK|action={}|{}",
                        idx,
                        action,
                        eccentricity_journal::format_campaign_compact(&st)
                    ),
                ),
                Err(e) => (true, format!("{}|U|CAMPAIGN|ERR|{}", idx, e)),
            }
        }
        "step" | "run" => match eccentricity_journal::advance_campaign_units(&cfg.workspace, pool, steps) {
            Ok((_, compact)) => (
                false,
                format!("{}|U|CAMPAIGN|OK|action=step({})|{}", idx, steps, compact),
            ),
            Err(e) => (true, format!("{}|U|CAMPAIGN|ERR|{}", idx, e)),
        },
        "findings" => {
            let rows = eccentricity_journal::read_recent_findings(&cfg.workspace, f_limit);
            let mut lines = vec![format!(
                "{}|U|CAMPAIGN|OK|action=findings|count={}",
                idx,
                rows.len()
            )];
            for r in rows {
                lines.push(format!("{}|U|CAMP_FINDING|{}", idx, r));
            }
            (false, lines.join("\n"))
        }
        _ => {
            let st = eccentricity_journal::load_or_seed_campaign(&cfg.workspace);
            let mut lines = vec![format!(
                "{}|U|CAMPAIGN|OK|{}",
                idx,
                eccentricity_journal::format_campaign_compact(&st)
            )];
            for (si, s) in st.stages.iter().enumerate() {
                lines.push(format!(
                    "{}|U|CAMP_STAGE|n={}|day={}|id={}|pillar={}|done={}/{}|hrs={:.1}|best={:.2}|disc={}|status={}|summary={}",
                    idx,
                    si + 1,
                    s.day,
                    s.id,
                    s.pillar,
                    s.units_done,
                    s.units_total,
                    s.target_hours,
                    s.best_score,
                    s.discoveries,
                    s.status,
                    s.best_summary
                ));
            }
            (false, lines.join("\n"))
        }
    }
}

/// Dispatches `U:results|U:opt_missions|U:missions(...)`.
pub fn dispatch_results_op(idx: usize, inner: &str, pool: &ParallelPool) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    let mut action = "status".to_string();
    let mut steps = 8usize;
    let mut limit = 12usize;
    for part in inner.split([',', ';']) {
        let pt = part.trim();
        if pt.is_empty() {
            continue;
        }
        if let Some((k, v)) = pt.split_once('=') {
            match k.trim().to_ascii_lowercase().as_str() {
                "step" | "steps" => {
                    action = "step".into();
                    if let Ok(n) = v.trim().parse::<usize>() {
                        steps = n.clamp(1, 40);
                    }
                }
                "top" | "n" | "limit" => {
                    if let Ok(n) = v.trim().parse::<usize>() {
                        limit = n.clamp(1, 50);
                    }
                }
                _ => {}
            }
        } else {
            action = pt.to_ascii_lowercase();
        }
    }
    match action.as_str() {
        "seed" | "init" | "reset" => {
            let reset = action == "reset";
            match deep_opt_missions::seed_opt_missions(&cfg.workspace, reset) {
                Ok(st) => (
                    false,
                    format!(
                        "{}|U|RESULTS|OK|action={}|{}",
                        idx,
                        action,
                        deep_opt_missions::format_missions_compact(&st)
                    ),
                ),
                Err(e) => (true, format!("{}|U|RESULTS|ERR|{}", idx, e)),
            }
        }
        "harvest" | "ack" => match deep_opt_missions::harvest_good_results(&cfg.workspace) {
            Ok(h) => (
                false,
                format!("{}|U|RESULTS|OK|action=harvest|harvested={}", idx, h),
            ),
            Err(e) => (true, format!("{}|U|RESULTS|ERR|{}", idx, e)),
        },
        "prune" => match deep_opt_missions::prune_stagnant_missions(&cfg.workspace, 120, false) {
            Ok(rep) => (
                false,
                format!(
                    "{}|U|RESULTS|OK|action=prune|pruned_now={}|already_pruned={}|active={}|active_ids=[{}]",
                    idx,
                    rep.pruned_now.len(),
                    rep.already_pruned,
                    rep.active_ids.len(),
                    rep.active_ids.join(",")
                ),
            ),
            Err(e) => (true, format!("{}|U|RESULTS|ERR|{}", idx, e)),
        },
        "unprune" => match deep_opt_missions::unprune_missions(&cfg.workspace, "all") {
            Ok(ids) => (
                false,
                format!(
                    "{}|U|RESULTS|OK|action=unprune|restored={}|ids=[{}]",
                    idx,
                    ids.len(),
                    ids.join(",")
                ),
            ),
            Err(e) => (true, format!("{}|U|RESULTS|ERR|{}", idx, e)),
        },
        "step" | "run" => match deep_opt_missions::advance_opt_missions(&cfg.workspace, pool, steps) {
            Ok((_, maybe_gr, compact)) => {
                let sum = deep_opt_missions::read_good_results_summary(&cfg.workspace);
                let mut lines = vec![format!(
                    "{}|U|RESULTS|OK|action=step({})|new={}|total={}|{}",
                    idx, steps, sum.new_count, sum.total, compact
                )];
                if let Some(gr) = maybe_gr {
                    lines.push(format!(
                        "{}|U|GOOD_RESULT|id={}|status={}|sub={}|imp=+{:.1}%|target={}|finding={}|action={}|oracle={}",
                        idx, gr.id, gr.status, gr.subsystem, gr.improvement_pct, gr.target, gr.finding, gr.action, gr.oracle
                    ));
                }
                (false, lines.join("\n"))
            }
            Err(e) => (true, format!("{}|U|RESULTS|ERR|{}", idx, e)),
        },
        "new" | "all" => {
            let only_new = action == "new";
            let sum = deep_opt_missions::read_good_results_summary(&cfg.workspace);
            let rows = deep_opt_missions::read_good_results(&cfg.workspace, only_new, limit);
            let mut lines = vec![format!(
                "{}|U|RESULTS|OK|action={}|total={}|new={}|harvested={}",
                idx, action, sum.total, sum.new_count, sum.harvested_count
            )];
            for gr in rows {
                lines.push(format!(
                    "{}|U|GOOD_RESULT|id={}|status={}|sub={}|imp=+{:.1}%|target={}|finding={}|action={}|oracle={}",
                    idx, gr.id, gr.status, gr.subsystem, gr.improvement_pct, gr.target, gr.finding, gr.action, gr.oracle
                ));
            }
            (false, lines.join("\n"))
        }
        _ => {
            let st = deep_opt_missions::load_or_seed_opt_missions(&cfg.workspace);
            let sum = deep_opt_missions::read_good_results_summary(&cfg.workspace);
            let rows = deep_opt_missions::read_good_results(&cfg.workspace, true, 8);
            let mut lines = vec![format!(
                "{}|U|RESULTS|OK|total={}|new={}|harvested={}|{}",
                idx,
                sum.total,
                sum.new_count,
                sum.harvested_count,
                deep_opt_missions::format_missions_compact(&st)
            )];
            for m in &st.missions {
                lines.push(format!(
                    "{}|U|OPT_MISSION|id={}|wk={}|sub={}|done={}/{}|hrs={:.1}|best={:.2}|good={}|status={}|{}",
                    idx, m.id, m.week_focus, m.subsystem, m.units_done, m.units_total, m.target_hours, m.best_score, m.good_results_found, m.status, m.best_summary
                ));
            }
            for gr in rows {
                lines.push(format!(
                    "{}|U|GOOD_RESULT|id={}|status={}|sub={}|imp=+{:.1}%|target={}|finding={}|action={}|oracle={}",
                    idx, gr.id, gr.status, gr.subsystem, gr.improvement_pct, gr.target, gr.finding, gr.action, gr.oracle
                ));
            }
            (false, lines.join("\n"))
        }
    }
}


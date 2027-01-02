//! Updatable, Hot-Reloadable Periodically Rolling Work Engine (`DEEP_CALC_ROLLING_WORK.txt`,
//! format `DCRW1`) for `sc_top_runs_deep_calc` and `sc_top_runs`.
//!
//! Converts background deep-calculation tasks into configurable, inspectable,
//! periodically rolling work streams with:
//! - Persistent declarative schedule (`DEEP_CALC_ROLLING_WORK.txt`) supporting
//!   live runtime updates via CLI, `U:deep(...)` DSL, Win32 Tray, or direct text editing.
//! - Automatic hot-reload detection (`manifest_sha` mismatch -> `spec_rev += 1` + ledger log).
//! - Per-stream and global periodic epoch rolling (time window OR target-runs rollover).
//! - Builtin work streams (Tasks 1..=14) plus custom `custom_dsl` periodic streams.

use std::path::Path;

use stackc::deep_io::{
    append_progress_log_entry, append_rolling_ledger, compute_workspace_fingerprint, now_secs,
    read_text_lossy, write_atomic_str,
};
use stackc::sae;

pub const ROLLING_WORK_FILE: &str = "DEEP_CALC_ROLLING_WORK.txt";
pub const DEFAULT_GLOBAL_ROLL_WINDOW_SECS: u64 = 7 * 24 * 3600;

#[derive(Clone, Debug)]
pub struct RollingWorkItem {
    pub id: String,
    pub kind: String, // "builtin" | "custom_dsl"
    pub enabled: bool,
    pub priority: u8, // 1..=10
    pub cadence_cycles: usize,
    pub cadence_secs: u64,
    pub roll_window_secs: u64,
    pub units_per_run: usize,
    pub epoch_gen: usize,
    pub epoch_started_ts: u64,
    pub runs_in_epoch: usize,
    pub target_runs_per_epoch: usize,
    pub total_runs: usize,
    pub total_rolls: usize,
    pub last_run_cycle: usize,
    pub last_run_ts: u64,
    pub last_status: String,
    pub last_summary: String,
    pub params: String,
}

#[derive(Clone, Debug)]
pub struct RollingWorkState {
    pub version: usize,
    pub spec_rev: usize,
    pub epoch_gen: usize,
    pub epoch_started_ts: u64,
    pub roll_window_secs: u64,
    pub total_rolls: usize,
    pub cycles_run: usize,
    pub auto_sync_ws: bool,
    pub ws_fp: String,
    pub manifest_sha: String,
    pub items: Vec<RollingWorkItem>,
}

#[derive(Clone, Debug)]
pub struct RollingWorkSummary {
    pub exists: bool,
    pub spec_rev: usize,
    pub epoch_gen: usize,
    pub total_rolls: usize,
    pub enabled_count: usize,
    pub total_count: usize,
    pub custom_count: usize,
    pub global_rem_hours: f64,
    pub compact_line: String,
}

fn encode_pipe_safe(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '%' => out.push_str("%25"),
            '|' => out.push_str("%7C"),
            '\r' | '\n' => out.push(' '),
            _ => out.push(ch),
        }
    }
    out.trim().to_string()
}

fn decode_pipe_safe(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if &bytes[i..i + 3] == b"%7C" {
                out.push('|');
                i += 3;
                continue;
            }
            if &bytes[i..i + 3] == b"%25" {
                out.push('%');
                i += 3;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn clean_id(s: &str) -> String {
    s.trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

pub fn is_recursive_dsl(dsl: &str) -> bool {
    let low = dsl.to_ascii_lowercase();
    let compact: String = low.chars().filter(|c| !c.is_whitespace()).collect();
    compact.contains("u:deep(run") || compact.contains("u:deep(cycle")
}

fn default_item(
    id: &str,
    priority: u8,
    cadence_cycles: usize,
    cadence_secs: u64,
    window_hours: u64,
    units_per_run: usize,
    target_runs_per_epoch: usize,
    params: &str,
    now: u64,
) -> RollingWorkItem {
    RollingWorkItem {
        id: id.to_string(),
        kind: "builtin".to_string(),
        enabled: true,
        priority,
        cadence_cycles,
        cadence_secs,
        roll_window_secs: (window_hours * 3600).max(60),
        units_per_run: units_per_run.max(1),
        epoch_gen: 1,
        epoch_started_ts: now,
        runs_in_epoch: 0,
        target_runs_per_epoch,
        total_runs: 0,
        total_rolls: 0,
        last_run_cycle: 0,
        last_run_ts: 0,
        last_status: "PENDING".to_string(),
        last_summary: String::new(),
        params: params.to_string(),
    }
}

pub fn default_builtin_items(now: u64) -> Vec<RollingWorkItem> {
    vec![
        default_item("work_fiber_sweep", 5, 2, 300, 24, 1, 240, "grid=10x8", now),
        default_item("work_hyperfocal_pareto", 5, 2, 300, 24, 1, 240, "grid=12x10", now),
        default_item("work_msop_scan", 9, 1, 120, 24, 1, 360, "plan_items=8", now),
        default_item("work_engine_amdahl", 7, 2, 300, 24, 1, 240, "res=640x360", now),
        default_item("work_sae_audit", 7, 3, 600, 48, 1, 180, "verify=full", now),
        default_item("work_solver_verify", 6, 3, 600, 48, 1, 180, "suite=all", now),
        default_item("work_creative_campaign", 8, 1, 60, 72, 1, 720, "sync_campaign=true", now),
        default_item("work_eccentricity_journal", 7, 12, 1800, 72, 1, 60, "checkpoint_mod=60", now),
        default_item("work_opt_missions", 9, 1, 60, 504, 1, 2000, "sync_missions=true", now),
        default_item("work_bug_hunt", 10, 6, 900, 24, 1, 96, "full_scan=true", now),
        default_item("work_arch_audit", 9, 6, 900, 48, 1, 96, "full_scan=true", now),
        default_item("work_8brain_coevolution", 10, 1, 60, 168, 1, 500, "mode=coevolution", now),
        default_item("work_coworkers_32b", 10, 1, 60, 168, 1, 500, "mode=adaptive_32bit_2plus2", now),
        default_item("work_neural_quests", 7, 12, 1800, 72, 1, 60, "auto_prune=true", now),
        default_item("work_neural_pipe", 8, 1, 120, 72, 1, 360, "sync=true", now),
        default_item("work_log_pruning", 8, 16, 1800, 24, 1, 48, "max_kb=160", now),
        default_item("work_hf_conic_ecstatica", 10, 1, 60, 24, 1, 480, "mode=conic_ecstatica,cands=24", now),
        default_item("work_lm4_256m_evo", 10, 1, 45, 168, 4, 600, "mode=4main_4train_256m_partial_merge", now),
        default_item("work_lm4_corpus_curate", 9, 4, 180, 168, 2, 240, "vault_max=4GB,net_cap=2MBs,qwen_rwkv=true", now),
        default_item(
            "work_alpha_evolve",
            10,
            1,
            120,
            168,
            2,
            400,
            "weekly_load=400,first=evo_ecstatica_real_gfx_phys",
            now,
        ),
    ]
}

pub fn default_rolling_work(ws: &Path) -> RollingWorkState {
    let now = now_secs();
    let mut st = RollingWorkState {
        version: 1,
        spec_rev: 1,
        epoch_gen: 1,
        epoch_started_ts: now,
        roll_window_secs: DEFAULT_GLOBAL_ROLL_WINDOW_SECS,
        total_rolls: 0,
        cycles_run: 0,
        auto_sync_ws: true,
        ws_fp: compute_workspace_fingerprint(ws),
        manifest_sha: String::new(),
        items: default_builtin_items(now),
    };
    st.manifest_sha = compute_spec_sha(&st);
    st
}

/// Computes an offline SHA-256 digest over declarative schedule settings so
/// manual edits to `DEEP_CALC_ROLLING_WORK.txt` are auto-detected on load.
pub fn compute_spec_sha(st: &RollingWorkState) -> String {
    let mut raw = format!(
        "v={}|gw={}|sync={}|",
        st.version, st.roll_window_secs, st.auto_sync_ws
    );
    for it in &st.items {
        raw.push_str(&format!(
            "{}:{}:{}:{}:{}:{}:{}:{}:{};",
            it.id,
            it.kind,
            it.enabled,
            it.priority,
            it.cadence_cycles,
            it.cadence_secs,
            it.roll_window_secs,
            it.units_per_run,
            it.target_runs_per_epoch
        ));
        raw.push_str(&encode_pipe_safe(&it.params));
        raw.push('|');
    }
    sae::sc_sha256_str(&raw)
}

fn parse_item_line(line: &str, now: u64) -> Option<RollingWorkItem> {
    let rest = line.strip_prefix("WORK|")?;
    let mut item = RollingWorkItem {
        id: String::new(),
        kind: "builtin".to_string(),
        enabled: true,
        priority: 5,
        cadence_cycles: 1,
        cadence_secs: 60,
        roll_window_secs: 24 * 3600,
        units_per_run: 1,
        epoch_gen: 1,
        epoch_started_ts: now,
        runs_in_epoch: 0,
        target_runs_per_epoch: 100,
        total_runs: 0,
        total_rolls: 0,
        last_run_cycle: 0,
        last_run_ts: 0,
        last_status: "PENDING".to_string(),
        last_summary: String::new(),
        params: String::new(),
    };
    for part in rest.split('|') {
        if let Some((k, v)) = part.split_once('=') {
            match k {
                "id" => item.id = clean_id(v),
                "kind" => item.kind = decode_pipe_safe(v),
                "enabled" => item.enabled = v.eq_ignore_ascii_case("true") || v == "1",
                "prio" | "priority" => item.priority = v.parse().unwrap_or(5).clamp(1, 10),
                "cad_cyc" | "cadence_cycles" => {
                    item.cadence_cycles = v.parse().unwrap_or(1).max(1)
                }
                "cad_s" | "cadence_secs" => item.cadence_secs = v.parse().unwrap_or(60),
                "win_s" | "roll_window_secs" => {
                    item.roll_window_secs = v.parse().unwrap_or(24 * 3600).max(60)
                }
                "units" | "units_per_run" => item.units_per_run = v.parse().unwrap_or(1).max(1),
                "gen" | "epoch_gen" => item.epoch_gen = v.parse().unwrap_or(1).max(1),
                "epoch_ts" => item.epoch_started_ts = v.parse().unwrap_or(now),
                "runs_epoch" => item.runs_in_epoch = v.parse().unwrap_or(0),
                "target_runs" => item.target_runs_per_epoch = v.parse().unwrap_or(100),
                "total_runs" => item.total_runs = v.parse().unwrap_or(0),
                "total_rolls" => item.total_rolls = v.parse().unwrap_or(0),
                "last_cyc" => item.last_run_cycle = v.parse().unwrap_or(0),
                "last_ts" => item.last_run_ts = v.parse().unwrap_or(0),
                "status" => item.last_status = decode_pipe_safe(v),
                "summary" => item.last_summary = decode_pipe_safe(v),
                "params" => item.params = decode_pipe_safe(v),
                _ => {}
            }
        }
    }
    if item.id.is_empty() {
        None
    } else {
        Some(item)
    }
}

pub fn save_rolling_work(ws: &Path, st: &mut RollingWorkState) -> Result<(), String> {
    st.manifest_sha = compute_spec_sha(st);
    let mut lines = Vec::with_capacity(st.items.len() + 6);
    lines.push("# sc_top_runs_deep_calc — UPDATABLE PERIODICALLY ROLLING WORK SCHEDULE (DCRW1)".to_string());
    lines.push("# Edit values safely here or via: sc_top_runs --batch \"U:deep(work_update,<id>,<k=v,...>)\" / sc_top_runs_deep_calc --work-update".to_string());
    lines.push("# WORK keys: enabled=true|false, prio=1..10, cad_cyc>=1, cad_s>=0, win_s>=60, units>=1, target_runs>=0, params=...".to_string());
    lines.push(format!(
        "DCRW1|ver={}|rev={}|gen={}|epoch_ts={}|win_s={}|rolls={}|cycles={}|auto_sync={}|ws_fp={}|spec_sha={}",
        st.version,
        st.spec_rev,
        st.epoch_gen,
        st.epoch_started_ts,
        st.roll_window_secs,
        st.total_rolls,
        st.cycles_run,
        st.auto_sync_ws,
        encode_pipe_safe(&st.ws_fp),
        st.manifest_sha
    ));
    for it in &st.items {
        lines.push(format!(
            "WORK|id={}|kind={}|enabled={}|prio={}|cad_cyc={}|cad_s={}|win_s={}|units={}|gen={}|epoch_ts={}|runs_epoch={}|target_runs={}|total_runs={}|total_rolls={}|last_cyc={}|last_ts={}|status={}|params={}|summary={}",
            encode_pipe_safe(&it.id),
            encode_pipe_safe(&it.kind),
            it.enabled,
            it.priority,
            it.cadence_cycles,
            it.cadence_secs,
            it.roll_window_secs,
            it.units_per_run,
            it.epoch_gen,
            it.epoch_started_ts,
            it.runs_in_epoch,
            it.target_runs_per_epoch,
            it.total_runs,
            it.total_rolls,
            it.last_run_cycle,
            it.last_run_ts,
            encode_pipe_safe(&it.last_status),
            encode_pipe_safe(&it.params),
            encode_pipe_safe(&it.last_summary),
        ));
    }
    let path = ws.join(ROLLING_WORK_FILE);
    write_atomic_str(&path, &(lines.join("\n") + "\n"))
}

fn log_work_update(ws: &Path, source: &str, rev: usize, detail: &str) {
    let ts = now_secs();
    let msg = format!(
        "WORK_UPDATE|ts={}|source={}|spec_rev={}|detail={}",
        ts,
        encode_pipe_safe(source),
        rev,
        encode_pipe_safe(detail)
    );
    append_rolling_ledger(ws, &msg);
    let _ = append_progress_log_entry(ws, "sc_top_runs_deep_calc", "WORK_UPDATE", &msg);
}

pub fn load_or_seed_rolling_work(ws: &Path) -> RollingWorkState {
    let path = ws.join(ROLLING_WORK_FILE);
    let Some(txt) = read_text_lossy(&path) else {
        let mut st = default_rolling_work(ws);
        let _ = save_rolling_work(ws, &mut st);
        return st;
    };

    let now = now_secs();
    let mut st = RollingWorkState {
        version: 1,
        spec_rev: 1,
        epoch_gen: 1,
        epoch_started_ts: now,
        roll_window_secs: DEFAULT_GLOBAL_ROLL_WINDOW_SECS,
        total_rolls: 0,
        cycles_run: 0,
        auto_sync_ws: true,
        ws_fp: String::new(),
        manifest_sha: String::new(),
        items: Vec::new(),
    };
    let mut found_hdr = false;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("DCRW1|") {
            found_hdr = true;
            for part in rest.split('|') {
                if let Some((k, v)) = part.split_once('=') {
                    match k {
                        "ver" => st.version = v.parse().unwrap_or(1),
                        "rev" => st.spec_rev = v.parse().unwrap_or(1).max(1),
                        "gen" => st.epoch_gen = v.parse().unwrap_or(1).max(1),
                        "epoch_ts" => st.epoch_started_ts = v.parse().unwrap_or(now),
                        "win_s" => st.roll_window_secs = v.parse().unwrap_or(DEFAULT_GLOBAL_ROLL_WINDOW_SECS).max(60),
                        "rolls" => st.total_rolls = v.parse().unwrap_or(0),
                        "cycles" => st.cycles_run = v.parse().unwrap_or(0),
                        "auto_sync" => st.auto_sync_ws = v.eq_ignore_ascii_case("true") || v == "1",
                        "ws_fp" => st.ws_fp = decode_pipe_safe(v),
                        "spec_sha" => st.manifest_sha = v.trim().to_string(),
                        _ => {}
                    }
                }
            }
        } else if line.starts_with("WORK|") {
            if let Some(it) = parse_item_line(line, now) {
                st.items.push(it);
            }
        }
    }

    if !found_hdr || st.items.is_empty() {
        let mut fresh = default_rolling_work(ws);
        let _ = save_rolling_work(ws, &mut fresh);
        return fresh;
    }

    // Merge any newly introduced builtin work items without clobbering existing config
    let mut added_builtins = false;
    for def in default_builtin_items(now) {
        if !st.items.iter().any(|it| it.id == def.id) {
            st.items.push(def);
            added_builtins = true;
        }
    }

    let computed_sha = compute_spec_sha(&st);
    if !st.manifest_sha.is_empty() && st.manifest_sha != computed_sha && !added_builtins {
        st.spec_rev += 1;
        log_work_update(
            ws,
            "file_edit",
            st.spec_rev,
            &format!("items={}|hot_reloaded=true", st.items.len()),
        );
        let _ = save_rolling_work(ws, &mut st);
    } else if added_builtins || st.manifest_sha.is_empty() {
        let _ = save_rolling_work(ws, &mut st);
    }
    st
}

/// Checks per-stream and global periodic rolling windows / target-run quotas,
/// rolling completed or expired epochs seamlessly to Generation N+1.
pub fn roll_work_epochs_if_needed(
    ws: &Path,
    st: &mut RollingWorkState,
    now: u64,
    ws_fp: &str,
) -> usize {
    let mut rolls = 0usize;
    for it in &mut st.items {
        if !it.enabled {
            continue;
        }
        let win_expired = now.saturating_sub(it.epoch_started_ts) >= it.roll_window_secs.max(60);
        let runs_reached = it.target_runs_per_epoch > 0 && it.runs_in_epoch >= it.target_runs_per_epoch;
        if win_expired || runs_reached {
            let reason = if win_expired { "window_expired" } else { "target_runs" };
            let from_gen = it.epoch_gen;
            let to_gen = from_gen + 1;
            let runs = it.runs_in_epoch;
            it.epoch_gen = to_gen;
            it.total_rolls += 1;
            it.epoch_started_ts = now;
            it.runs_in_epoch = 0;
            it.last_status = "ROLLED".to_string();
            rolls += 1;
            append_rolling_ledger(
                ws,
                &format!(
                    "ROLLWORK|ts={}|id={}|reason={}|from_gen={}|to_gen={}|runs={}|ws_fp={}",
                    now,
                    it.id,
                    reason,
                    from_gen,
                    to_gen,
                    runs,
                    encode_pipe_safe(ws_fp)
                ),
            );
        }
    }

    if now.saturating_sub(st.epoch_started_ts) >= st.roll_window_secs.max(60) {
        let from_gen = st.epoch_gen;
        let to_gen = from_gen + 1;
        st.epoch_gen = to_gen;
        st.total_rolls += 1;
        st.epoch_started_ts = now;
        rolls += 1;
        append_rolling_ledger(
            ws,
            &format!(
                "ROLLWORK_ALL|ts={}|reason=global_window|from_gen={}|to_gen={}|spec_rev={}|ws_fp={}",
                now,
                from_gen,
                to_gen,
                st.spec_rev,
                encode_pipe_safe(ws_fp)
            ),
        );
    }

    st.ws_fp = ws_fp.to_string();
    rolls
}

fn is_code_sensitive(id: &str) -> bool {
    matches!(
        id,
        "work_msop_scan"
            | "work_bug_hunt"
            | "work_arch_audit"
            | "work_sae_audit"
            | "work_8brain_coevolution"
            | "work_coworkers_32b"
            | "work_eccentricity_journal"
            | "work_alpha_evolve"
    )
}

pub fn find_item<'a>(st: &'a RollingWorkState, id: &str) -> Option<&'a RollingWorkItem> {
    st.items.iter().find(|it| it.id == id)
}

pub fn find_item_mut<'a>(st: &'a mut RollingWorkState, id: &str) -> Option<&'a mut RollingWorkItem> {
    st.items.iter_mut().find(|it| it.id == id)
}

pub fn is_work_due(
    st: &RollingWorkState,
    id: &str,
    cycle_id: usize,
    now: u64,
    code_changed: bool,
    force_initial: bool,
) -> bool {
    let Some(it) = find_item(st, id) else {
        return false;
    };
    if !it.enabled {
        return false;
    }
    if force_initial || it.total_runs == 0 || it.last_summary.is_empty() {
        return true;
    }
    if code_changed && st.auto_sync_ws && is_code_sensitive(id) {
        return true;
    }
    let (eff_cyc, eff_sec) = if it.last_status == "DEMAND_PRUNED" {
        (
            it.cadence_cycles.max(1).saturating_mul(8),
            it.cadence_secs.max(120).saturating_mul(4),
        )
    } else {
        (it.cadence_cycles.max(1), it.cadence_secs)
    };
    let cyc_due = cycle_id.saturating_sub(it.last_run_cycle) >= eff_cyc;
    let sec_due = eff_sec > 0 && now.saturating_sub(it.last_run_ts) >= eff_sec;
    cyc_due || sec_due
}

/// Jittered variant of `is_work_due` applying deterministic `±15%` LHL cadence jitter
/// to break harmonic thundering-herd spikes while preserving immediate runs for initial,
/// empty, or code-sensitive dirty-workspace tasks.
pub fn is_work_due_jittered(
    st: &RollingWorkState,
    id: &str,
    cycle_id: usize,
    now: u64,
    code_changed: bool,
    force_initial: bool,
) -> bool {
    let Some(it) = find_item(st, id) else {
        return false;
    };
    if !it.enabled {
        return false;
    }
    if force_initial || it.total_runs == 0 || it.last_summary.is_empty() {
        return true;
    }
    if code_changed && st.auto_sync_ws && is_code_sensitive(id) {
        return true;
    }
    let (base_cyc, base_sec) = if it.last_status == "DEMAND_PRUNED" {
        (
            it.cadence_cycles.max(1).saturating_mul(8),
            it.cadence_secs.max(120).saturating_mul(4),
        )
    } else {
        (it.cadence_cycles.max(1), it.cadence_secs)
    };
    let (eff_cyc, eff_sec) = crate::deep_cycle_opt::jittered_cadence(
        id,
        base_cyc,
        base_sec,
        it.epoch_gen,
        it.last_run_cycle,
    );
    let cyc_due = cycle_id.saturating_sub(it.last_run_cycle) >= eff_cyc;
    let sec_due = eff_sec > 0 && now.saturating_sub(it.last_run_ts) >= eff_sec;
    cyc_due || sec_due
}

pub fn item_priority(st: &RollingWorkState, id: &str) -> u8 {
    find_item(st, id).map(|it| it.priority).unwrap_or(5)
}

pub fn record_work_run(
    st: &mut RollingWorkState,
    id: &str,
    cycle_id: usize,
    now: u64,
    status: &str,
    summary: &str,
) {
    if let Some(it) = find_item_mut(st, id) {
        it.runs_in_epoch += 1;
        it.total_runs += 1;
        it.last_run_cycle = cycle_id;
        it.last_run_ts = now;
        it.last_status = status.to_string();
        it.last_summary = summary.to_string();
    }
}

pub fn cached_work_summary(st: &RollingWorkState, id: &str) -> Option<String> {
    let it = find_item(st, id)?;
    if !it.enabled {
        return Some(if it.last_summary.is_empty() {
            "paused".to_string()
        } else {
            it.last_summary.clone()
        });
    }
    if it.last_summary.is_empty() {
        None
    } else {
        Some(it.last_summary.clone())
    }
}

pub fn item_units(st: &RollingWorkState, id: &str, default_units: usize) -> usize {
    find_item(st, id)
        .map(|it| it.units_per_run.max(1))
        .unwrap_or(default_units.max(1))
}

pub fn item_window_secs(st: &RollingWorkState, id: &str) -> Option<u64> {
    find_item(st, id).map(|it| it.roll_window_secs.max(60))
}

pub fn item_param<'a>(st: &'a RollingWorkState, id: &str, key: &str) -> Option<&'a str> {
    let it = find_item(st, id)?;
    for tok in it.params.split([',', ';']) {
        if let Some((k, v)) = tok.trim().split_once('=') {
            if k.trim().eq_ignore_ascii_case(key) {
                return Some(v.trim());
            }
        }
    }
    None
}

pub fn item_dsl_op(it: &RollingWorkItem) -> Option<String> {
    for tok in it.params.split([';', ',']) {
        if let Some((k, v)) = tok.trim().split_once('=') {
            if k.trim().eq_ignore_ascii_case("dsl") {
                let d = v.trim();
                if !d.is_empty() {
                    return Some(d.to_string());
                }
            }
        }
    }
    None
}

fn upsert_param(params: &str, key: &str, val: &str) -> String {
    let mut kept: Vec<String> = Vec::new();
    let mut updated = false;
    for tok in params.split(';') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Some((k, _)) = t.split_once('=') {
            if k.trim().eq_ignore_ascii_case(key) {
                kept.push(format!("{}={}", k.trim(), val));
                updated = true;
                continue;
            }
        }
        kept.push(t.to_string());
    }
    if !updated {
        kept.push(format!("{}={}", key, val));
    }
    kept.join(";")
}

fn apply_kv_to_state(
    st: &mut RollingWorkState,
    id: &str,
    kv_spec: &str,
) -> Result<RollingWorkItem, String> {
    let mut global_win_s: Option<u64> = None;
    let mut global_sync: Option<bool> = None;

    // Pre-validate global and item kv pairs before mutating
    let pairs: Vec<(&str, &str)> = kv_spec
        .split([',', ';', '|'])
        .filter_map(|p| {
            let t = p.trim();
            t.split_once('=').map(|(k, v)| (k.trim(), v.trim()))
        })
        .collect();
    if pairs.is_empty() {
        return Err("no key=value pairs provided".to_string());
    }

    for &(k, v) in &pairs {
        if k.eq_ignore_ascii_case("dsl") && is_recursive_dsl(v) {
            return Err("recursive u:deep(run/cycle) DSL disallowed in rolling work".to_string());
        }
        match k.to_ascii_lowercase().as_str() {
            "global_window_h" => {
                if let Ok(h) = v.parse::<u64>() {
                    global_win_s = Some((h * 3600).max(60));
                }
            }
            "global_window_d" => {
                if let Ok(d) = v.parse::<u64>() {
                    global_win_s = Some((d * 24 * 3600).max(60));
                }
            }
            "auto_sync_ws" | "auto_sync" => {
                global_sync = Some(v.eq_ignore_ascii_case("true") || v == "1");
            }
            _ => {}
        }
    }

    if let Some(gw) = global_win_s {
        st.roll_window_secs = gw;
    }
    if let Some(gs) = global_sync {
        st.auto_sync_ws = gs;
    }

    let it = find_item_mut(st, id).ok_or_else(|| format!("unknown_work_id:{}", id))?;
    for &(k, v) in &pairs {
        match k.to_ascii_lowercase().as_str() {
            "enabled" => it.enabled = v.eq_ignore_ascii_case("true") || v == "1",
            "priority" | "prio" => it.priority = v.parse().unwrap_or(it.priority).clamp(1, 10),
            "cadence" | "cadence_cycles" | "cad_cyc" => {
                it.cadence_cycles = v.parse().unwrap_or(it.cadence_cycles).max(1)
            }
            "cadence_s" | "cadence_secs" | "cad_s" => {
                it.cadence_secs = v.parse().unwrap_or(it.cadence_secs)
            }
            "window_s" | "roll_window_secs" | "win_s" => {
                it.roll_window_secs = v.parse().unwrap_or(it.roll_window_secs).max(60)
            }
            "window_h" => {
                if let Ok(h) = v.parse::<u64>() {
                    it.roll_window_secs = (h * 3600).max(60);
                }
            }
            "window_d" => {
                if let Ok(d) = v.parse::<u64>() {
                    it.roll_window_secs = (d * 24 * 3600).max(60);
                }
            }
            "units" | "units_per_run" => {
                it.units_per_run = v.parse().unwrap_or(it.units_per_run).clamp(1, 50)
            }
            "target_runs" => {
                it.target_runs_per_epoch = v.parse().unwrap_or(it.target_runs_per_epoch)
            }
            "params" => it.params = v.to_string(),
            "dsl" => it.params = upsert_param(&it.params, "dsl", v),
            "global_window_h" | "global_window_d" | "auto_sync_ws" | "auto_sync" => {}
            other => {
                it.params = upsert_param(&it.params, other, v);
            }
        }
    }
    Ok(it.clone())
}

pub fn update_work_item_kv(
    ws: &Path,
    id: &str,
    kv_spec: &str,
) -> Result<RollingWorkItem, String> {
    let cid = clean_id(id);
    if cid.is_empty() {
        return Err("empty work id".to_string());
    }
    let mut st = load_or_seed_rolling_work(ws);
    let updated = apply_kv_to_state(&mut st, &cid, kv_spec)?;
    st.spec_rev += 1;
    save_rolling_work(ws, &mut st)?;
    log_work_update(ws, "work_update", st.spec_rev, &format!("{}|{}", cid, kv_spec));
    Ok(updated)
}

pub fn add_or_upsert_custom_work(
    ws: &Path,
    id: &str,
    dsl: &str,
    kv_spec: &str,
) -> Result<RollingWorkItem, String> {
    let cid = clean_id(id);
    if cid.is_empty() {
        return Err("empty custom work id".to_string());
    }
    let trim_dsl = dsl.trim();
    if trim_dsl.is_empty() {
        return Err("empty dsl for custom work".to_string());
    }
    if is_recursive_dsl(trim_dsl) {
        return Err("recursive u:deep(run/cycle) DSL disallowed in custom work".to_string());
    }

    let mut st = load_or_seed_rolling_work(ws);
    let now = now_secs();
    if let Some(existing) = find_item_mut(&mut st, &cid) {
        existing.params = upsert_param(&existing.params, "dsl", trim_dsl);
        if existing.kind != "builtin" {
            existing.kind = "custom_dsl".to_string();
        }
    } else {
        st.items.push(RollingWorkItem {
            id: cid.clone(),
            kind: "custom_dsl".to_string(),
            enabled: true,
            priority: 6,
            cadence_cycles: 2,
            cadence_secs: 300,
            roll_window_secs: 24 * 3600,
            units_per_run: 1,
            epoch_gen: 1,
            epoch_started_ts: now,
            runs_in_epoch: 0,
            target_runs_per_epoch: 200,
            total_runs: 0,
            total_rolls: 0,
            last_run_cycle: 0,
            last_run_ts: 0,
            last_status: "PENDING".to_string(),
            last_summary: String::new(),
            params: format!("dsl={}", trim_dsl),
        });
    }

    if !kv_spec.trim().is_empty() {
        let _ = apply_kv_to_state(&mut st, &cid, kv_spec)?;
    }
    let item = find_item(&st, &cid)
        .cloned()
        .ok_or_else(|| "custom_upsert_missing".to_string())?;
    st.spec_rev += 1;
    save_rolling_work(ws, &mut st)?;
    log_work_update(ws, "work_add", st.spec_rev, &format!("{}|dsl={}", cid, trim_dsl));
    Ok(item)
}

pub fn set_work_enabled(ws: &Path, id: &str, enabled: bool) -> Result<RollingWorkItem, String> {
    update_work_item_kv(ws, id, &format!("enabled={}", enabled))
}

pub fn remove_work_item(ws: &Path, id: &str) -> Result<String, String> {
    let cid = clean_id(id);
    let mut st = load_or_seed_rolling_work(ws);
    let Some(pos) = st.items.iter().position(|it| it.id == cid) else {
        return Err(format!("unknown_work_id:{}", cid));
    };
    let action = if st.items[pos].kind == "custom_dsl" {
        st.items.remove(pos);
        "removed"
    } else {
        st.items[pos].enabled = false;
        "disabled_builtin"
    };
    st.spec_rev += 1;
    save_rolling_work(ws, &mut st)?;
    log_work_update(ws, "work_remove", st.spec_rev, &format!("{}={}", cid, action));
    Ok(format!("{}({})", cid, action))
}

pub fn roll_work_now(ws: &Path, target: &str) -> Result<(usize, String), String> {
    let mut st = load_or_seed_rolling_work(ws);
    let now = now_secs();
    let ws_fp = compute_workspace_fingerprint(ws);
    let tgt = target.trim();
    let mut rolled = 0usize;

    if tgt.is_empty() || tgt.eq_ignore_ascii_case("all") {
        let from_gen = st.epoch_gen;
        let to_gen = from_gen + 1;
        st.epoch_gen = to_gen;
        st.total_rolls += 1;
        st.epoch_started_ts = now;
        for it in &mut st.items {
            if it.enabled {
                let it_from = it.epoch_gen;
                it.epoch_gen += 1;
                it.total_rolls += 1;
                it.epoch_started_ts = now;
                let prev_runs = it.runs_in_epoch;
                it.runs_in_epoch = 0;
                it.last_status = "ROLLED".to_string();
                rolled += 1;
                append_rolling_ledger(
                    ws,
                    &format!(
                        "ROLLWORK|ts={}|id={}|reason=manual_all|from_gen={}|to_gen={}|runs={}|ws_fp={}",
                        now,
                        it.id,
                        it_from,
                        it.epoch_gen,
                        prev_runs,
                        encode_pipe_safe(&ws_fp)
                    ),
                );
            }
        }
        append_rolling_ledger(
            ws,
            &format!(
                "ROLLWORK_ALL|ts={}|reason=manual|from_gen={}|to_gen={}|items={}|spec_rev={}|ws_fp={}",
                now,
                from_gen,
                to_gen,
                rolled,
                st.spec_rev,
                encode_pipe_safe(&ws_fp)
            ),
        );
    } else {
        let cid = clean_id(tgt);
        let it = find_item_mut(&mut st, &cid)
            .ok_or_else(|| format!("unknown_work_id:{}", cid))?;
        let from_gen = it.epoch_gen;
        let prev_runs = it.runs_in_epoch;
        it.epoch_gen += 1;
        it.total_rolls += 1;
        it.epoch_started_ts = now;
        it.runs_in_epoch = 0;
        it.last_status = "ROLLED".to_string();
        rolled = 1;
        let to_gen = it.epoch_gen;
        append_rolling_ledger(
            ws,
            &format!(
                "ROLLWORK|ts={}|id={}|reason=manual|from_gen={}|to_gen={}|runs={}|ws_fp={}",
                now,
                cid,
                from_gen,
                to_gen,
                prev_runs,
                encode_pipe_safe(&ws_fp)
            ),
        );
    }

    st.ws_fp = ws_fp;
    save_rolling_work(ws, &mut st)?;
    Ok((rolled, format_rolling_work_compact(&st)))
}

pub fn reset_rolling_work(ws: &Path) -> Result<RollingWorkState, String> {
    let mut st = default_rolling_work(ws);
    save_rolling_work(ws, &mut st)?;
    log_work_update(ws, "work_reset", st.spec_rev, &format!("items={}", st.items.len()));
    Ok(st)
}

pub fn format_rolling_work_compact(st: &RollingWorkState) -> String {
    let enabled = st.items.iter().filter(|it| it.enabled).count();
    let custom = st.items.iter().filter(|it| it.kind == "custom_dsl").count();
    let now = now_secs();
    let age_h = (now.saturating_sub(st.epoch_started_ts) as f64) / 3600.0;
    let rem_h = (st.roll_window_secs as f64 / 3600.0 - age_h).max(0.0);
    format!(
        "rev={}|gen={}|enabled={}/{}|custom={}|rolls={}|cycles={}|rem_h={:.1}",
        st.spec_rev,
        st.epoch_gen,
        enabled,
        st.items.len(),
        custom,
        st.total_rolls,
        st.cycles_run,
        rem_h
    )
}

pub fn read_rolling_work_summary(ws: &Path) -> RollingWorkSummary {
    let exists = ws.join(ROLLING_WORK_FILE).is_file();
    let st = load_or_seed_rolling_work(ws);
    let enabled_count = st.items.iter().filter(|it| it.enabled).count();
    let custom_count = st.items.iter().filter(|it| it.kind == "custom_dsl").count();
    let now = now_secs();
    let age_h = (now.saturating_sub(st.epoch_started_ts) as f64) / 3600.0;
    let global_rem_hours = (st.roll_window_secs as f64 / 3600.0 - age_h).max(0.0);
    let compact_line = format_rolling_work_compact(&st);
    RollingWorkSummary {
        exists,
        spec_rev: st.spec_rev,
        epoch_gen: st.epoch_gen,
        total_rolls: st.total_rolls,
        enabled_count,
        total_count: st.items.len(),
        custom_count,
        global_rem_hours,
        compact_line,
    }
}

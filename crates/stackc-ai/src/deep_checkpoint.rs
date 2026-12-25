//! Power-Loss Durable Phase Checkpoint & Auto-Resume Engine for `sc_top_runs_deep_calc`.
//!
//! Persists phase-level progress atomically with a synced `.bak` mirror inside
//! `<workspace>/target/deep_calc/checkpoint.state` so unexpected power cuts or sudden
//! termination resume the interrupted cycle cleanly without losing finished phases.
//!
//! Pure Rust (`std`-only), zero external crates, leaf dependency (`deep_io` only).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use stackc::deep_io::{
    append_progress_log_entry, now_secs, read_text_with_backup, sanitize_field,
    write_durable_with_backup,
};

pub const CHECKPOINT_REL_PATH: &str = "target/deep_calc/checkpoint.state";
pub const CHECKPOINT_TOTAL_PHASES: usize = 17;

#[derive(Clone, Debug, Default)]
pub struct DeepCalcCheckpoint {
    pub cycle_id: usize,
    pub in_progress: bool,
    pub last_completed_phase: usize,
    pub phase_name: String,
    pub started_ts: u64,
    pub updated_ts: u64,
    pub last_clean_shutdown_ts: u64,
    pub recoveries_total: usize,
    pub last_recovery_note: String,
    pub saved_user_paused: bool,
    pub used_backup: bool,
    pub phase_summaries: BTreeMap<String, String>,
}

pub fn checkpoint_file_path(workspace: &Path) -> PathBuf {
    workspace.join("target").join("deep_calc").join("checkpoint.state")
}

pub fn load_checkpoint(workspace: &Path) -> DeepCalcCheckpoint {
    let path = checkpoint_file_path(workspace);
    let Some((txt, used_backup)) = read_text_with_backup(&path, "DCCK1|") else {
        return DeepCalcCheckpoint::default();
    };
    let mut ckpt = DeepCalcCheckpoint {
        used_backup,
        ..DeepCalcCheckpoint::default()
    };
    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("DCCK1|") {
            for part in rest.split('|') {
                if let Some((k, v)) = part.split_once('=') {
                    match k {
                        "cycle" => ckpt.cycle_id = v.parse().unwrap_or(0),
                        "in_prog" => ckpt.in_progress = v == "true" || v == "1",
                        "phase" => ckpt.last_completed_phase = v.parse().unwrap_or(0),
                        "phase_name" => ckpt.phase_name = v.to_string(),
                        "started" => ckpt.started_ts = v.parse().unwrap_or(0),
                        "updated" => ckpt.updated_ts = v.parse().unwrap_or(0),
                        "clean_ts" => ckpt.last_clean_shutdown_ts = v.parse().unwrap_or(0),
                        "recoveries" => ckpt.recoveries_total = v.parse().unwrap_or(0),
                        "note" => ckpt.last_recovery_note = v.to_string(),
                        "paused" => ckpt.saved_user_paused = v == "true" || v == "1",
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("PHASE|") {
            if let Some((k, v)) = rest.split_once('=') {
                if !k.trim().is_empty() {
                    ckpt.phase_summaries.insert(k.trim().to_string(), v.to_string());
                }
            }
        }
    }
    ckpt
}

pub fn save_checkpoint(workspace: &Path, ckpt: &mut DeepCalcCheckpoint) -> Result<(), String> {
    if ckpt.updated_ts == 0 {
        ckpt.updated_ts = now_secs();
    }
    let mut lines = Vec::with_capacity(ckpt.phase_summaries.len() + 3);
    lines.push(format!(
        "DCCK1|cycle={}|in_prog={}|phase={}|phase_name={}|started={}|updated={}|clean_ts={}|recoveries={}|note={}|paused={}",
        ckpt.cycle_id,
        ckpt.in_progress,
        ckpt.last_completed_phase,
        sanitize_field(&ckpt.phase_name),
        ckpt.started_ts,
        ckpt.updated_ts,
        ckpt.last_clean_shutdown_ts,
        ckpt.recoveries_total,
        sanitize_field(&ckpt.last_recovery_note),
        ckpt.saved_user_paused
    ));
    for (k, v) in &ckpt.phase_summaries {
        lines.push(format!("PHASE|{}={}", sanitize_field(k), sanitize_field(v)));
    }
    let payload = lines.join("\n") + "\n";
    let path = checkpoint_file_path(workspace);
    write_durable_with_backup(&path, payload.as_bytes())
}

/// Begins a new cycle or seamlessly resumes an interrupted cycle after power loss/crash.
pub fn begin_or_resume_cycle(
    workspace: &Path,
    next_cycle_id: usize,
    now_s: u64,
) -> (DeepCalcCheckpoint, bool) {
    let mut ckpt = load_checkpoint(workspace);
    let ts = if now_s > 0 { now_s } else { now_secs() };
    let can_resume = ckpt.in_progress
        && ckpt.cycle_id > 0
        && ckpt.last_completed_phase > 0
        && ckpt.last_completed_phase < CHECKPOINT_TOTAL_PHASES;

    if can_resume {
        ckpt.recoveries_total += 1;
        ckpt.updated_ts = ts;
        ckpt.last_recovery_note = format!(
            "resumed_cycle_{}_from_phase_{}_{}",
            ckpt.cycle_id,
            ckpt.last_completed_phase,
            if ckpt.used_backup { "via_bak" } else { "primary" }
        );
        let _ = append_progress_log_entry(
            workspace,
            "sc_top_runs_deep_calc",
            "POWER_RECOVERY",
            &ckpt.last_recovery_note,
        );
        let _ = save_checkpoint(workspace, &mut ckpt);
        return (ckpt, true);
    }

    ckpt.cycle_id = next_cycle_id.max(1);
    ckpt.in_progress = true;
    ckpt.last_completed_phase = 0;
    ckpt.phase_name = "init".to_string();
    ckpt.started_ts = ts;
    ckpt.updated_ts = ts;
    ckpt.phase_summaries.clear();
    let _ = save_checkpoint(workspace, &mut ckpt);
    (ckpt, false)
}

/// Durably checkpoints one completed phase so unexpected power loss skips finished work on restart.
pub fn mark_phase_done(
    workspace: &Path,
    ckpt: &mut DeepCalcCheckpoint,
    phase_idx: usize,
    phase_name: &str,
    summary_key: &str,
    summary_val: &str,
) {
    ckpt.last_completed_phase = phase_idx;
    ckpt.phase_name = phase_name.to_string();
    ckpt.updated_ts = now_secs();
    ckpt.phase_summaries
        .insert(summary_key.to_string(), summary_val.to_string());
    let _ = save_checkpoint(workspace, ckpt);
}

/// Marks the active cycle completed and commits durable state.
pub fn complete_cycle_checkpoint(
    workspace: &Path,
    ckpt: &mut DeepCalcCheckpoint,
    now_s: u64,
) {
    ckpt.in_progress = false;
    ckpt.last_completed_phase = CHECKPOINT_TOTAL_PHASES;
    ckpt.phase_name = "completed".to_string();
    ckpt.updated_ts = if now_s > 0 { now_s } else { now_secs() };
    let _ = save_checkpoint(workspace, ckpt);
}

/// Records an intentional daemon pause/shutdown state across restarts.
pub fn mark_clean_shutdown(workspace: &Path, user_paused: bool, now_s: u64) {
    let mut ckpt = load_checkpoint(workspace);
    let ts = if now_s > 0 { now_s } else { now_secs() };
    ckpt.last_clean_shutdown_ts = ts;
    ckpt.updated_ts = ts;
    ckpt.saved_user_paused = user_paused;
    let _ = save_checkpoint(workspace, &mut ckpt);
}

pub fn verify_checkpoint_roundtrip_assets(ckpt: &DeepCalcCheckpoint) -> bool {
    ckpt.last_completed_phase <= CHECKPOINT_TOTAL_PHASES
}

pub fn format_checkpoint_compact(ckpt: &DeepCalcCheckpoint) -> String {
    if ckpt.cycle_id == 0 && ckpt.recoveries_total == 0 {
        return "cycle=0|phase=0/16|state=READY|recoveries=0".to_string();
    }
    format!(
        "cycle={}|phase={}/{}|state={}|recoveries={}|note={}",
        ckpt.cycle_id,
        ckpt.last_completed_phase,
        CHECKPOINT_TOTAL_PHASES,
        if ckpt.in_progress { "IN_PROGRESS" } else { "CLEAN" },
        ckpt.recoveries_total,
        if ckpt.last_recovery_note.is_empty() {
            "none"
        } else {
            ckpt.last_recovery_note.as_str()
        }
    )
}

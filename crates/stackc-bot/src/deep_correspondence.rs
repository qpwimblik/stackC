//! Compact Durable AI Correspondence Log (`correspondence.txt`).
//!
//! Pure leaf module (`fan_out = 2`: `deep_docs_facade::deep_io` and
//! `deep_docs_facade::deep_weekly_digest`, `cycles = 0`, zero `.unwrap()` in non-test code).
//! Tracks concise operational and communication compliments, concerns, issues, and
//! concrete solutions for how the AI and user can think and work more optimally,
//! mirrored to `%USERPROFILE%\sae_lib\correspondence.txt` under a strict `12 KB` rolling cap.

use std::path::{Path, PathBuf};

use stackc_ai::deep_docs_facade::deep_io::{
    format_utc_datetime, now_secs, read_text_lossy, read_text_with_backup, sanitize_field,
    write_durable_with_backup,
};
use stackc_ai::deep_docs_facade::deep_weekly_digest::resolve_sae_lib_dir_for_digest;

pub const CORRESPONDENCE_FILE: &str = "correspondence.txt";
pub const MAX_CORR_ENTRIES: usize = 24;
pub const MAX_CORR_BYTES: usize = 12 * 1024;
const CORR_HEADER_MAGIC: &str = "SC BOT / RWKV AI CORRESPONDENCE LOG";
const CORR_SYNC_COOLDOWN_SECS: u64 = 600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorrKind {
    Concern,
    Issue,
    Compliment,
    Solution,
}

impl CorrKind {
    pub fn corr_kind_label(self) -> &'static str {
        match self {
            CorrKind::Concern => "CONCERN",
            CorrKind::Issue => "ISSUE",
            CorrKind::Compliment => "COMPLIMENT",
            CorrKind::Solution => "SOLUTION",
        }
    }

    pub fn corr_kind_from_label(s: &str) -> Self {
        match s.trim().to_ascii_uppercase().as_str() {
            "CONCERN" => CorrKind::Concern,
            "ISSUE" => CorrKind::Issue,
            "COMPLIMENT" => CorrKind::Compliment,
            _ => CorrKind::Solution,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CorrEntry {
    pub kind: CorrKind,
    pub ts: u64,
    pub topic: String,
    pub message: String,
    pub solution: String,
}

#[derive(Clone, Debug, Default)]
pub struct CorrOpsInput {
    pub arch_health: usize,
    pub bugs_open: usize,
    pub proof_passed: usize,
    pub proof_total: usize,
    pub lm4_val_loss: f32,
    pub lm4_merges_ok: usize,
    pub lm4_merges_rej: usize,
    pub rwkv_tps: f64,
    pub takeover_ready: bool,
    pub takeover_gates_passed: u8,
    pub takeover_blocker: String,
    pub ndb_entries: usize,
    pub em_engrams: usize,
    pub ram_avail_mb: usize,
    pub ai_reachable: bool,
}

pub fn correspondence_path(ws: &Path) -> PathBuf {
    ws.join(CORRESPONDENCE_FILE)
}

fn corr_clean_line(s: &str, max_chars: usize) -> String {
    sanitize_field(s)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(max_chars)
        .collect()
}

fn render_correspondence_txt(entries: &[CorrEntry]) -> String {
    let mut kept: Vec<&CorrEntry> = entries.iter().take(MAX_CORR_ENTRIES).collect();
    loop {
        let mut compliments = 0usize;
        let mut concerns = 0usize;
        let mut issues = 0usize;
        let mut solutions = 0usize;
        for e in &kept {
            match e.kind {
                CorrKind::Compliment => compliments += 1,
                CorrKind::Concern => concerns += 1,
                CorrKind::Issue => issues += 1,
                CorrKind::Solution => solutions += 1,
            }
        }
        let mut out = String::new();
        out.push_str(&format!("{} (correspondence.txt)\n", CORR_HEADER_MAGIC));
        out.push_str("Purpose: AI notes on operations, communication, concerns, issues, compliments & solutions.\n");
        out.push_str(&format!(
            "Summary: {} entries (<=12KB cap) | Compliments={} | Concerns={} | Issues={} | Solutions={}\n",
            kept.len(),
            compliments,
            concerns,
            issues,
            solutions
        ));
        out.push_str("--------------------------------------------------------------------------------\n");
        for e in &kept {
            let utc = format_utc_datetime(e.ts);
            out.push_str(&format!("[{}] {} | {}\n", e.kind.corr_kind_label(), utc, e.topic));
            out.push_str(&format!("  Message : {}\n", e.message));
            out.push_str(&format!("  Solution: {}\n\n", e.solution));
        }
        if out.len() <= MAX_CORR_BYTES || kept.len() <= 1 {
            if out.len() > MAX_CORR_BYTES {
                out.truncate(MAX_CORR_BYTES);
            }
            return out;
        }
        kept.pop();
    }
}

fn parse_utc_datetime_to_secs(s: &str) -> Option<u64> {
    let core = s.trim().strip_suffix("UTC").unwrap_or(s.trim()).trim();
    let (date_part, time_part) = core.split_once(' ')?;
    let mut dp = date_part.split('-');
    let year: i64 = dp.next()?.parse().ok()?;
    let month: i64 = dp.next()?.parse().ok()?;
    let day: i64 = dp.next()?.parse().ok()?;
    if dp.next().is_some() || year < 1970 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let mut tp = time_part.split(':');
    let hour: u64 = tp.next()?.parse().ok()?;
    let min: u64 = tp.next()?.parse().ok()?;
    if tp.next().is_some() || hour > 23 || min > 59 {
        return None;
    }
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = y / 400;
    let yoe = y - era * 400;
    let m_adj = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * m_adj + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    if days < 0 {
        return None;
    }
    Some((days as u64) * 86400 + hour * 3600 + min * 60)
}

fn should_mirror_correspondence(ws: &Path) -> bool {
    if cfg!(test) {
        return false;
    }
    let norm = |p: &Path| -> String {
        p.to_string_lossy()
            .replace('/', "\\")
            .trim_end_matches('\\')
            .to_ascii_lowercase()
    };
    let ws_norm = norm(ws);
    let raw_tmp = std::env::temp_dir();
    let tmp_norm = norm(&raw_tmp);
    if !tmp_norm.is_empty() && (ws_norm == tmp_norm || ws_norm.starts_with(&format!("{}\\", tmp_norm))) {
        return false;
    }
    if let Ok(canon_tmp) = std::fs::canonicalize(&raw_tmp) {
        let ct_norm = norm(&canon_tmp);
        if !ct_norm.is_empty() && (ws_norm == ct_norm || ws_norm.starts_with(&format!("{}\\", ct_norm))) {
            return false;
        }
    }
    true
}

fn parse_corr_header_line(line: &str) -> Option<(CorrKind, Option<u64>, String)> {
    let rest = line.strip_prefix('[')?;
    let close = rest.find(']')?;
    let kind = CorrKind::corr_kind_from_label(&rest[..close]);
    let after = rest[close + 1..].trim();
    let (parsed_ts, topic) = match after.split_once('|') {
        Some((ts_part, t)) => (parse_utc_datetime_to_secs(ts_part.trim()), t.trim().to_string()),
        None => (None, "General".to_string()),
    };
    Some((kind, parsed_ts, topic))
}

/// Loads rolling entries from `correspondence.txt` (falling back to `.bak` safely).
pub fn load_correspondence_entries(ws: &Path) -> Vec<CorrEntry> {
    let p = correspondence_path(ws);
    let raw = match read_text_with_backup(&p, CORR_HEADER_MAGIC) {
        Some((txt, _used_bak)) => txt,
        None => match read_text_lossy(&p) {
            Some(txt) => txt,
            None => return Vec::new(),
        },
    };
    let now = now_secs();
    let mut entries: Vec<CorrEntry> = Vec::new();
    let mut cur: Option<CorrEntry> = None;
    for line in raw.lines() {
        let tr = line.trim_end();
        if tr.starts_with('[') && tr.contains(']') && tr.contains('|') {
            if let Some(prev) = cur.take() {
                entries.push(prev);
            }
            if let Some((kind, parsed_ts, topic)) = parse_corr_header_line(tr) {
                cur = Some(CorrEntry {
                    kind,
                    ts: parsed_ts.unwrap_or(now),
                    topic,
                    message: String::new(),
                    solution: String::new(),
                });
            }
        } else if let Some(ref mut e) = cur {
            let trimmed = tr.trim_start();
            if let Some(m) = trimmed.strip_prefix("Message :") {
                e.message = m.trim().to_string();
            } else if let Some(s) = trimmed.strip_prefix("Solution:") {
                e.solution = s.trim().to_string();
            }
        }
    }
    if let Some(last) = cur.take() {
        entries.push(last);
    }
    entries.truncate(MAX_CORR_ENTRIES);
    entries
}

/// Saves entries atomically with `.bak` recovery and mirrors to `%USERPROFILE%\sae_lib\correspondence.txt`.
pub fn save_correspondence_entries(ws: &Path, entries: &[CorrEntry]) -> Result<String, String> {
    let rendered = render_correspondence_txt(entries);
    write_durable_with_backup(&correspondence_path(ws), rendered.as_bytes())?;
    if should_mirror_correspondence(ws) {
        let mirror = resolve_sae_lib_dir_for_digest().join(CORRESPONDENCE_FILE);
        if mirror != correspondence_path(ws) {
            if let Err(e) = write_durable_with_backup(&mirror, rendered.as_bytes()) {
                eprintln!("correspondence_mirror_warn: {}", e);
            }
        }
    }
    Ok(rendered)
}

/// Inserts or updates an entry deduplicated by `(kind, topic)` at the top of `correspondence.txt`.
pub fn upsert_correspondence_entry(
    ws: &Path,
    kind: CorrKind,
    topic: &str,
    message: &str,
    solution: &str,
) -> Result<usize, String> {
    let t_clean = corr_clean_line(topic, 72);
    let m_clean = corr_clean_line(message, 260);
    let s_clean = corr_clean_line(solution, 260);
    if t_clean.is_empty() || m_clean.is_empty() {
        return Ok(load_correspondence_entries(ws).len());
    }
    let mut entries = load_correspondence_entries(ws);
    let key_low = t_clean.to_ascii_lowercase();
    entries.retain(|e| !(e.kind == kind && e.topic.to_ascii_lowercase() == key_low));
    entries.insert(
        0,
        CorrEntry {
            kind,
            ts: now_secs(),
            topic: t_clean,
            message: m_clean,
            solution: if s_clean.is_empty() {
                "Keep monitoring and adjust as new runs complete.".to_string()
            } else {
                s_clean
            },
        },
    );
    entries.truncate(MAX_CORR_ENTRIES);
    let _ = save_correspondence_entries(ws, &entries)?;
    Ok(entries.len())
}

/// Reads formatted `correspondence.txt` text for display in the Deep Calc `Notes [8]` tab.
pub fn read_correspondence_text(ws: &Path) -> String {
    let p = correspondence_path(ws);
    if let Some((txt, _)) = read_text_with_backup(&p, CORR_HEADER_MAGIC) {
        return txt;
    }
    if let Some(txt) = read_text_lossy(&p) {
        return txt;
    }
    "SC BOT / RWKV AI CORRESPONDENCE LOG (correspondence.txt)\n\nNo entries yet. Click 'Refresh AI' to generate fresh operational notes, compliments, concerns, and solutions.".to_string()
}

fn corr_file_age_secs(ws: &Path) -> Option<u64> {
    let meta = std::fs::metadata(correspondence_path(ws)).ok()?;
    let modified = meta.modified().ok()?;
    let elapsed = modified.elapsed().ok()?;
    Some(elapsed.as_secs())
}

/// Syncs grounded operational reflections from live Deep Calc metrics into `correspondence.txt`.
/// Throttled to `CORR_SYNC_COOLDOWN_SECS` unless `force == true` or file does not yet exist.
pub fn sync_operational_correspondence(
    ws: &Path,
    ops: &CorrOpsInput,
    force: bool,
) -> Result<usize, String> {
    if !force {
        if let Some(age) = corr_file_age_secs(ws) {
            if age < CORR_SYNC_COOLDOWN_SECS {
                return Ok(load_correspondence_entries(ws).len());
            }
        }
    }

    let now = now_secs();
    let mut entries = load_correspondence_entries(ws);
    if ops.arch_health == 100 && ops.bugs_open == 0 {
        entries.retain(|e| !(e.kind == CorrKind::Issue && e.topic.eq_ignore_ascii_case("Codebase Health / Open Bugs")));
    }
    if ops.takeover_ready {
        entries.retain(|e| !(e.kind == CorrKind::Concern && e.topic.eq_ignore_ascii_case("RWKV Takeover Readiness")));
    }
    if ops.ram_avail_mb == 0 || ops.ram_avail_mb >= 2800 {
        entries.retain(|e| !(e.kind == CorrKind::Concern && e.topic.eq_ignore_ascii_case("System RAM Headroom")));
    }
    if ops.ai_reachable {
        entries.retain(|e| !(e.kind == CorrKind::Issue && e.topic.eq_ignore_ascii_case("Local AI Server Standby")));
    }
    let mut put = |kind: CorrKind, topic: &str, message: String, solution: String| {
        let key_low = topic.to_ascii_lowercase();
        entries.retain(|e| !(e.kind == kind && e.topic.to_ascii_lowercase() == key_low));
        entries.insert(
            0,
            CorrEntry {
                kind,
                ts: now,
                topic: topic.to_string(),
                message: corr_clean_line(&message, 260),
                solution: corr_clean_line(&solution, 260),
            },
        );
    };

    put(
        CorrKind::Solution,
        "Optimal Thinking & Prompting",
        format!(
            "Knowledge stores are healthy ({} Neural DB entries, {} Extended Mind engrams) and ready to guide responses without wasted lookups.",
            ops.ndb_entries, ops.em_engrams
        ),
        "Pair short feature cues (colors, controls, target module) with iterative in-thread follow-ups so RWKV and HTML Forge converge in fewer repair rounds.".to_string(),
    );

    if ops.arch_health == 100 && ops.bugs_open == 0 {
        put(
            CorrKind::Compliment,
            "Codebase Architecture & Zero-Bug Discipline",
            format!(
                "Clean engineering keeps architecture at {}/100 with 0 open bugs (proofs {}/{}).",
                ops.arch_health, ops.proof_passed, ops.proof_total.max(12)
            ),
            "Keep new code in compact leaf modules (fan_out <= 10, zero .unwrap()) so audits stay fast and reliable as capabilities expand.".to_string(),
        );
    } else {
        put(
            CorrKind::Issue,
            "Codebase Health / Open Bugs",
            format!(
                "Audit currently shows arch={}/100 and open_bugs={}.",
                ops.arch_health, ops.bugs_open
            ),
            "Run U:arch(scan) and U:deep(bug_hunt) to fix open items before adding larger features.".to_string(),
        );
    }

    if !ops.takeover_ready {
        let blk = if ops.takeover_blocker.is_empty() {
            "G1 coding parity".to_string()
        } else {
            ops.takeover_blocker.clone()
        };
        let tot_m = ops.lm4_merges_ok.saturating_add(ops.lm4_merges_rej);
        let acc_pct = if tot_m > 0 {
            (ops.lm4_merges_ok as f64) * 100.0 / (tot_m as f64)
        } else {
            0.0
        };
        let solution = if ops.lm4_val_loss < 0.85 && blk.starts_with("G7:") {
            "LM4 val_loss (< 0.85) and Gates 1-6 are strong; run periodic blind U:lm4(takeover_eval) rounds to finish the 3/3 Gate 7 stability streak.".to_string()
        } else if ops.lm4_val_loss < 0.85 {
            "LM4 val_loss is already below 0.85; focus blind verification prompts and LM4 coding merges on clearing the active gate cleanly.".to_string()
        } else {
            "Practice focused blind Rust, .sc, and unified-diff prompts in Chat so verified trajectories grow and LM4 val_loss keeps descending below 0.85.".to_string()
        };
        put(
            CorrKind::Concern,
            "RWKV Takeover Readiness",
            format!(
                "RWKV is at {}/7 gates ({:.1} tok/s, LM4 val={:.3}, lifetime merge acc={:.1}%). Next blocker: {}.",
                ops.takeover_gates_passed, ops.rwkv_tps, ops.lm4_val_loss, acc_pct, blk
            ),
            solution,
        );
    } else {
        put(
            CorrKind::Compliment,
            "RWKV Solo Coding Readiness",
            format!(
                "All 7/7 takeover gates are passing at {:.1} tok/s (LM4 val={:.3}).",
                ops.rwkv_tps, ops.lm4_val_loss
            ),
            "Continue light periodic blind verification checks to guard against regressions.".to_string(),
        );
    }

    if ops.ram_avail_mb > 0 && ops.ram_avail_mb < 2800 {
        put(
            CorrKind::Concern,
            "System RAM Headroom",
            format!(
                "Available RAM is tight at {} MB, which can slow local model loading and compilation.",
                ops.ram_avail_mb
            ),
            "Close unused heavy browser tabs or keep Inkling unloaded when running RWKV coding/HTML generation.".to_string(),
        );
    }

    if !ops.ai_reachable {
        put(
            CorrKind::Issue,
            "Local AI Server Standby",
            "Desktop Ollama server is not currently reachable; chat and HTML Forge rely on native/offline fallbacks.".to_string(),
            "Start Ollama or confirm the native RWKV runner is active when you want full live conversational creativity.".to_string(),
        );
    }

    entries.truncate(MAX_CORR_ENTRIES);
    let _ = save_correspondence_entries(ws, &entries)?;
    Ok(entries.len())
}

/// Logs a concise communication reflection into `correspondence.txt` after notable chat or HTML turns.
pub fn record_chat_correspondence_reflection(
    ws: &Path,
    is_html: bool,
    proof_ok: bool,
    repair_rounds: usize,
    verdict_useful: bool,
    user_prompt: &str,
    detail: &str,
) {
    let snippet = corr_clean_line(user_prompt, 84);
    let res = if is_html && proof_ok && repair_rounds == 0 {
        upsert_correspondence_entry(
            ws,
            CorrKind::Compliment,
            "Single-File HTML Craft",
            &format!("First-pass 10/10 verified HTML built cleanly for \"{}\" ({}).", snippet, detail),
            "Keep using clear short specs or follow-up tweaks in-thread to evolve html_user_evo.txt faster.",
        )
    } else if is_html && proof_ok {
        upsert_correspondence_entry(
            ws,
            CorrKind::Solution,
            "Faster First-Pass HTML Generation",
            &format!("Verified \"{}\" ({}) after {} auto-repair round(s).", snippet, detail, repair_rounds),
            "Naming desired controls, layout, and accent color up front helps RWKV hit 10/10 proofs in fewer repair rounds.",
        )
    } else if is_html && !proof_ok {
        upsert_correspondence_entry(
            ws,
            CorrKind::Issue,
            "HTML Proof Gate Blocked",
            &format!("Could not save HTML for \"{}\" because verification failed: {}.", snippet, detail),
            "Split complex HTML requests into a simpler core app first, then refine features step-by-step in-thread.",
        )
    } else if verdict_useful {
        upsert_correspondence_entry(
            ws,
            CorrKind::Compliment,
            "Actionable Codebase Direction",
            &format!("Your message \"{}\" gave clear direction adopted into {}.", snippet, detail),
            "Continuing to mention module names or measurable targets lets the AI prioritize optimal fixes immediately.",
        )
    } else if !proof_ok {
        upsert_correspondence_entry(
            ws,
            CorrKind::Concern,
            "Chat Clarity / Offline Fallback",
            &format!("Turn \"{}\" hit fallback/unproofed path ({}).", snippet, detail),
            "Verify the local AI server is running or break long multi-part questions into short focused prompts.",
        )
    } else {
        Ok(0)
    };
    if let Err(e) = res {
        eprintln!("correspondence_chat_warn: {}", e);
    }
}

/// Self-check verifying write, deduplicated upsert, reload, and `<= 12 KB` rolling cap.
pub fn verify_correspondence_assets() -> bool {
    let dir = std::env::temp_dir().join(format!("stackc_corr_self_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ok1 = upsert_correspondence_entry(
        &dir,
        CorrKind::Compliment,
        "Self Check",
        "Architecture is clean and verified.",
        "Keep modules compact and cycle-free.",
    )
    .is_ok();
    let ok2 = upsert_correspondence_entry(
        &dir,
        CorrKind::Compliment,
        "Self Check",
        "Updated note replaces duplicate cleanly.",
        "Keep entries concise.",
    )
    .ok()
        == Some(1);
    let txt = read_correspondence_text(&dir);
    let ok3 = txt.contains("Updated note") && txt.len() <= MAX_CORR_BYTES;
    let _ = std::fs::remove_dir_all(&dir);
    ok1 && ok2 && ok3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn correspondence_roundtrips_dedups_and_enforces_12kb_cap() {
        let dir = std::env::temp_dir().join(format!("stackc_corr_t_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(upsert_correspondence_entry(&dir, CorrKind::Compliment, "Arch", "Great 100/100 score.", "Keep fan_out <= 10.").is_ok());
        assert_eq!(upsert_correspondence_entry(&dir, CorrKind::Compliment, "Arch", "Updated 100/100 score.", "Stay zero-unwrap.").unwrap(), 1);
        for i in 0..35usize {
            let msg = "Detailed note on optimal learning and concise communication. ".repeat(4);
            let _ = upsert_correspondence_entry(&dir, CorrKind::Solution, &format!("Topic {}", i), &msg, "Apply concrete targeted step.");
        }
        let entries = load_correspondence_entries(&dir);
        assert!(entries.len() <= MAX_CORR_ENTRIES);
        let raw = read_correspondence_text(&dir);
        assert!(raw.len() <= MAX_CORR_BYTES, "len={}", raw.len());
        assert!(raw.contains(CORR_HEADER_MAGIC));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn correspondence_sync_and_chat_reflection_write_grounded_notes() {
        let dir = std::env::temp_dir().join(format!("stackc_corr_sync_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ops = CorrOpsInput {
            arch_health: 100,
            bugs_open: 0,
            proof_passed: 12,
            proof_total: 12,
            lm4_val_loss: 1.15,
            lm4_merges_ok: 20,
            lm4_merges_rej: 180,
            rwkv_tps: 181.6,
            takeover_ready: false,
            takeover_gates_passed: 4,
            takeover_blocker: "G1:code=75%<85%(3/4)".into(),
            ndb_entries: 165,
            em_engrams: 108,
            ram_avail_mb: 2200,
            ai_reachable: false,
        };
        let n = sync_operational_correspondence(&dir, &ops, true).unwrap();
        assert!(n >= 4, "n={}", n);
        record_chat_correspondence_reflection(&dir, true, true, 2, true, "build audio wave app", "wave.html");
        let txt = read_correspondence_text(&dir);
        assert!(txt.contains("[COMPLIMENT]") && txt.contains("[CONCERN]") && txt.contains("[ISSUE]") && txt.contains("[SOLUTION]"));
        assert!(txt.contains("wave.html") && txt.contains("RAM Headroom"));
        // Verify resolved issue is pruned automatically once arch_health=100 & bugs_open=0.
        let _ = upsert_correspondence_entry(&dir, CorrKind::Issue, "Codebase Health / Open Bugs", "arch=98/100", "Fix dup.");
        assert!(read_correspondence_text(&dir).contains("Codebase Health / Open Bugs"));
        let _ = sync_operational_correspondence(&dir, &ops, true);
        assert!(!read_correspondence_text(&dir).contains("Codebase Health / Open Bugs"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn correspondence_prunes_recovered_alerts_and_tailors_g7_solution() {
        let dir = std::env::temp_dir().join(format!("stackc_corr_g7_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = upsert_correspondence_entry(&dir, CorrKind::Concern, "System RAM Headroom", "Tight RAM 2200 MB", "Close tabs.");
        let _ = upsert_correspondence_entry(&dir, CorrKind::Issue, "Local AI Server Standby", "Ollama unreachable", "Start Ollama.");
        let ops = CorrOpsInput {
            arch_health: 100,
            bugs_open: 0,
            proof_passed: 12,
            proof_total: 12,
            lm4_val_loss: 0.79,
            lm4_merges_ok: 29228,
            lm4_merges_rej: 378140,
            rwkv_tps: 174.3,
            takeover_ready: false,
            takeover_gates_passed: 6,
            takeover_blocker: "G7:traj=600/500;tps=174;stk=1/3".into(),
            ndb_entries: 165,
            em_engrams: 108,
            ram_avail_mb: 8300,
            ai_reachable: true,
        };
        let _ = sync_operational_correspondence(&dir, &ops, true).unwrap();
        let txt = read_correspondence_text(&dir);
        assert!(!txt.contains("System RAM Headroom"), "stale RAM alert kept:\n{}", txt);
        assert!(!txt.contains("Local AI Server Standby"), "stale AI alert kept:\n{}", txt);
        assert!(txt.contains("Gate 7 stability streak"), "expected G7 guidance:\n{}", txt);
        assert!(!txt.contains("descending below 0.85"), "stale val_loss advice kept:\n{}", txt);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn correspondence_preserves_utc_timestamp_and_skips_temp_mirror() {
        let ts = 1_797_766_500_u64;
        let formatted = format_utc_datetime(ts);
        let parsed = parse_utc_datetime_to_secs(&formatted);
        assert_eq!(parsed, Some((ts / 60) * 60), "formatted={}", formatted);
        assert!(!should_mirror_correspondence(&std::env::temp_dir().join("stackc_corr_self_123")));
    }
}

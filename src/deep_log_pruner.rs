//! Unified Full Logging Pruning & Write-Time Log Governance for `sc_top_runs`
//! and `sc_top_runs_deep_calc`.
//!
//! Manages all 9 workspace log, journal, and ledger files offline without losing
//! active findings (`OPEN` bugs/arch items, `status=NEW` good results) or splitting
//! multi-line journal entries:
//! 1. `deep calc.txt` (progress log: consecutive `[xN]` burst collapse + tiered line/byte cap)
//! 2. `CREATIVITY_ECCENTRICITY_JOURNAL.txt` (whole `CEJ1|` entry retention by count & bytes)
//! 3. `DEEP_CALC_PHILOSOPHY_FINDINGS.txt` (stage `NEW_BEST`/`STAGE_DONE` + recent tail)
//! 4. `DEEP_CALC_GOOD_RESULTS.txt` (all `status=NEW` preserved + capped recent/top harvested)
//! 5. `DEEP_CALC_ROLLING_LEDGER.txt` (capped recent `WAKEUP|`/`ROLL|` tail)
//! 6. `deep_calc.log` (plain tail cap)
//! 7. `sae_updater.log` (plain tail cap)
//! 8. `DEEP_CALC_BUG_FIXES.txt` (all `OPEN` bugs preserved + capped `FIXED` history)
//! 9. `DEEP_CALC_ARCH_UPGRADES.txt` (all `OPEN` arch items + `HUB|` preserved + capped `UPGRADED`)

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use crate::deep_io::{now_secs, read_text_lossy, write_atomic_str};

pub const PROGRESS_LOG_FILE: &str = "deep calc.txt";
pub const JOURNAL_FILE: &str = "CREATIVITY_ECCENTRICITY_JOURNAL.txt";
pub const FINDINGS_FILE: &str = "DEEP_CALC_PHILOSOPHY_FINDINGS.txt";
pub const GOOD_RESULTS_FILE: &str = "DEEP_CALC_GOOD_RESULTS.txt";
pub const ROLLING_LEDGER_FILE: &str = "DEEP_CALC_ROLLING_LEDGER.txt";
pub const DEEP_CALC_LOG_FILE: &str = "deep_calc.log";
pub const SAE_UPDATER_LOG_FILE: &str = "sae_updater.log";
pub const BUG_FIXES_FILE: &str = "DEEP_CALC_BUG_FIXES.txt";
pub const ARCH_UPGRADES_FILE: &str = "DEEP_CALC_ARCH_UPGRADES.txt";
pub const SOTA_RESEARCH_LOG_FILE: &str = "DEEP_CALC_SOTA_RESEARCH_LOG.txt";

pub const PROGRESS_MAX_LINES: usize = 80;
pub const PROGRESS_MAX_BYTES: usize = 16 * 1024;
pub const PROGRESS_KEEP_TAIL: usize = 24;

pub const JOURNAL_KEEP_ENTRIES: usize = 10;
pub const JOURNAL_MIN_ENTRIES: usize = 4;
pub const JOURNAL_MAX_BYTES: usize = 36 * 1024;

pub const FINDINGS_MAX_LINES: usize = 90;
pub const FINDINGS_MAX_BYTES: usize = 20 * 1024;

pub const GOOD_RESULTS_MAX_RECORDS: usize = 48;
pub const GOOD_RESULTS_MIN_HARVESTED_TAIL: usize = 6;

pub const ROLLING_LEDGER_MAX_LINES: usize = 50;
pub const ROLLING_LEDGER_MAX_BYTES: usize = 12 * 1024;

pub const PLAIN_LOG_MAX_LINES: usize = 100;
pub const PLAIN_LOG_MAX_BYTES: usize = 16 * 1024;

pub const RESOLVED_LEDGER_MAX_DONE: usize = 16;

pub const ALPHA_EVOLVE_PROPOSALS_DIR: &str = "target/alpha_evolve/proposals";
pub const ALPHA_EVOLVE_MAX_PROPOSALS_PER_TRACK: usize = 2;
pub const ALPHA_EVOLVE_MAX_PROPOSALS_TOTAL: usize = 10;
pub const ALPHA_EVOLVE_MAX_PROPOSALS_BYTES: usize = 48 * 1024;

pub const AUTO_PRUNE_TOTAL_BYTES_TRIGGER: u64 = 160 * 1024;
pub const AUTO_PRUNE_CYCLE_INTERVAL: usize = 12;
pub const STORAGE_BUDGET_BYTES: u64 = 4096 * 1024;

#[derive(Clone, Debug)]
pub struct LogFilePruneStat {
    pub file: String,
    pub kind: String,
    pub exists: bool,
    pub before_bytes: u64,
    pub after_bytes: u64,
    pub before_lines: usize,
    pub after_lines: usize,
    pub before_records: usize,
    pub after_records: usize,
    pub dropped_records: usize,
    pub collapsed_bursts: usize,
    pub pruned: bool,
}

#[derive(Clone, Debug)]
pub struct FullLogPruneReport {
    pub ts: u64,
    pub dry_run: bool,
    pub total_before_bytes: u64,
    pub total_after_bytes: u64,
    pub total_reclaimed_bytes: u64,
    pub total_dropped_records: usize,
    pub total_collapsed_bursts: usize,
    pub files_pruned: usize,
    pub files: Vec<LogFilePruneStat>,
    pub summary_line: String,
}

fn empty_stat(file: &str, kind: &str) -> LogFilePruneStat {
    LogFilePruneStat {
        file: file.to_string(),
        kind: kind.to_string(),
        exists: false,
        before_bytes: 0,
        after_bytes: 0,
        before_lines: 0,
        after_lines: 0,
        before_records: 0,
        after_records: 0,
        dropped_records: 0,
        collapsed_bursts: 0,
        pruned: false,
    }
}

fn read_existing(path: &Path) -> Option<(String, u64)> {
    let md = fs::metadata(path).ok()?;
    let text = read_text_lossy(path)?;
    Some((text, md.len()))
}

fn count_lines_norm(s: &str) -> usize {
    if s.is_empty() {
        0
    } else {
        s.lines().count()
    }
}

fn join_lines_trailing_nl(lines: &[String]) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

fn finish_text_prune(
    path: &Path,
    file: &str,
    kind: &str,
    before_text: &str,
    before_bytes: u64,
    after_text: String,
    before_records: usize,
    after_records: usize,
    dropped_records: usize,
    collapsed_bursts: usize,
    dry_run: bool,
) -> LogFilePruneStat {
    let before_lines = count_lines_norm(before_text);
    let after_lines = count_lines_norm(&after_text);
    let after_bytes = after_text.len() as u64;
    let changed = after_text != before_text && (after_bytes <= before_bytes || collapsed_bursts > 0 || dropped_records > 0);
    if changed && !dry_run {
        let _ = write_atomic_str(path, &after_text);
    }
    LogFilePruneStat {
        file: file.to_string(),
        kind: kind.to_string(),
        exists: true,
        before_bytes,
        after_bytes: if changed { after_bytes } else { before_bytes },
        before_lines,
        after_lines: if changed { after_lines } else { before_lines },
        before_records,
        after_records: if changed { after_records } else { before_records },
        dropped_records: if changed { dropped_records } else { 0 },
        collapsed_bursts: if changed { collapsed_bursts } else { 0 },
        pruned: changed,
    }
}

fn parse_burst_suffix(detail: &str) -> (&str, usize) {
    let trimmed = detail.trim_end();
    if let Some(pos) = trimmed.rfind(" [x") {
        let rest = &trimmed[pos + 3..];
        if let Some(num_str) = rest.strip_suffix(']') {
            if !num_str.is_empty() && num_str.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(n) = num_str.parse::<usize>() {
                    return (&trimmed[..pos], n.max(1));
                }
            }
        }
    }
    (trimmed, 1)
}

#[derive(Clone)]
struct ParsedLogLine {
    src: String,
    event: String,
    prefix_without_detail: String,
    base_detail: String,
    burst_count: usize,
    raw: String,
}

fn parse_progress_log_line(line: &str) -> Option<ParsedLogLine> {
    if !line.starts_with("LOG|") {
        return None;
    }
    let parts: Vec<&str> = line.splitn(7, '|').collect();
    if parts.len() < 7 {
        return None;
    }
    let src = parts[2].strip_prefix("src=").unwrap_or("").to_string();
    let event = parts[3].strip_prefix("event=").unwrap_or("").to_string();
    let prefix_without_detail = format!(
        "{}|{}|{}|{}|{}|{}",
        parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
    );
    let (base_detail, burst_count) = parse_burst_suffix(parts[6]);
    Some(ParsedLogLine {
        src,
        event,
        prefix_without_detail,
        base_detail: base_detail.to_string(),
        burst_count,
        raw: line.to_string(),
    })
}

fn is_high_signal_progress_event(event: &str) -> bool {
    matches!(
        event,
        "MILESTONE"
            | "GOOD_RESULT"
            | "BUG_FIX"
            | "ARCH_UPGRADE"
            | "LOG_PRUNE"
            | "CREATIVE_DISCOVERY"
            | "ALPHA_EVOLVE"
            | "ALPHA_EVOLVE_GAIN"
            | "EVOLVE_PRUNE"
            | "WEEK_ROLL"
    )
}

fn collapse_and_trim_progress_lines(
    log_lines: &[&str],
    max_lines: usize,
    max_bytes: usize,
    header_bytes: usize,
) -> (Vec<String>, usize, usize) {
    let mut collapsed: Vec<ParsedLogLine> = Vec::with_capacity(log_lines.len());
    let mut collapsed_bursts = 0usize;

    for raw in log_lines {
        if let Some(parsed) = parse_progress_log_line(raw) {
            if let Some(last) = collapsed.last_mut() {
                if last.src == parsed.src
                    && last.event == parsed.event
                    && last.base_detail == parsed.base_detail
                {
                    let total = last.burst_count.saturating_add(parsed.burst_count);
                    let rendered = format!(
                        "{}|{} [x{}]",
                        parsed.prefix_without_detail, parsed.base_detail, total
                    );
                    last.prefix_without_detail = parsed.prefix_without_detail;
                    last.burst_count = total;
                    last.raw = rendered;
                    collapsed_bursts += 1;
                    continue;
                }
            }
            collapsed.push(parsed);
        } else {
            collapsed.push(ParsedLogLine {
                src: String::new(),
                event: String::new(),
                prefix_without_detail: String::new(),
                base_detail: (*raw).to_string(),
                burst_count: 1,
                raw: (*raw).to_string(),
            });
        }
    }

    if collapsed.is_empty() {
        return (Vec::new(), collapsed_bursts, 0);
    }

    let tail_keep = PROGRESS_KEEP_TAIL.min(collapsed.len());
    let head_len = collapsed.len().saturating_sub(tail_keep);
    let mut keep = vec![true; collapsed.len()];
    let mut kept_count = collapsed.len();
    let mut est_bytes = header_bytes
        + collapsed
            .iter()
            .map(|x| x.raw.len() + 1)
            .sum::<usize>();

    // Pass 1: drop oldest low-signal head records first until under limits.
    for idx in 0..head_len {
        if kept_count <= max_lines && est_bytes <= max_bytes {
            break;
        }
        if !is_high_signal_progress_event(&collapsed[idx].event) {
            keep[idx] = false;
            kept_count -= 1;
            est_bytes = est_bytes.saturating_sub(collapsed[idx].raw.len() + 1);
        }
    }

    // Pass 2: if still over limit, drop oldest remaining head records, then oldest tail beyond last 12.
    if kept_count > max_lines || est_bytes > max_bytes {
        let hard_tail = 12usize.min(collapsed.len());
        let droppable_end = collapsed.len().saturating_sub(hard_tail);
        for idx in 0..droppable_end {
            if kept_count <= max_lines && est_bytes <= max_bytes {
                break;
            }
            if keep[idx] {
                keep[idx] = false;
                kept_count -= 1;
                est_bytes = est_bytes.saturating_sub(collapsed[idx].raw.len() + 1);
            }
        }
    }

    let dropped_records = keep.iter().filter(|&&k| !k).count();
    let kept_lines: Vec<String> = collapsed
        .into_iter()
        .zip(keep.into_iter())
        .filter_map(|(item, k)| if k { Some(item.raw) } else { None })
        .collect();

    (kept_lines, collapsed_bursts, dropped_records)
}

/// Prune `deep calc.txt` by collapsing consecutive `[xN]` bursts and applying
/// tiered retention (high-signal events + newest tail) within byte/line budgets.
pub fn prune_progress_log(root: &Path, dry_run: bool) -> LogFilePruneStat {
    let path = root.join(PROGRESS_LOG_FILE);
    let Some((text, before_bytes)) = read_existing(&path) else {
        return empty_stat(PROGRESS_LOG_FILE, "progress_log");
    };

    let mut header_lines: Vec<String> = Vec::new();
    let mut log_lines: Vec<&str> = Vec::new();
    let mut seen_log = false;
    for line in text.lines() {
        if !seen_log && !line.starts_with("LOG|") {
            header_lines.push(line.to_string());
        } else {
            seen_log = true;
            if !line.trim().is_empty() {
                log_lines.push(line);
            }
        }
    }

    let before_records = log_lines.len();
    let header_bytes: usize = header_lines.iter().map(|s| s.len() + 1).sum();
    let (kept_logs, collapsed_bursts, dropped_records) =
        collapse_and_trim_progress_lines(&log_lines, PROGRESS_MAX_LINES, PROGRESS_MAX_BYTES, header_bytes);
    let after_records = kept_logs.len();

    let mut out_lines = header_lines;
    out_lines.extend(kept_logs);
    let after_text = join_lines_trailing_nl(&out_lines);

    finish_text_prune(
        &path,
        PROGRESS_LOG_FILE,
        "progress_log",
        &text,
        before_bytes,
        after_text,
        before_records,
        after_records,
        dropped_records,
        collapsed_bursts,
        dry_run,
    )
}

/// Prune `CREATIVITY_ECCENTRICITY_JOURNAL.txt` strictly on `CEJ1|` entry
/// boundaries, keeping the newest entries within count and byte caps.
pub fn prune_creativity_journal(root: &Path, dry_run: bool) -> LogFilePruneStat {
    let path = root.join(JOURNAL_FILE);
    let Some((text, before_bytes)) = read_existing(&path) else {
        return empty_stat(JOURNAL_FILE, "creativity_journal");
    };

    let (header, blocks): (String, Vec<String>) = if let Some(first_idx) = text.find("CEJ1|") {
        let hdr = text[..first_idx].to_string();
        let body = &text[first_idx..];
        let mut parsed = Vec::new();
        for chunk in body.split("\nCEJ1|") {
            let trimmed = chunk.trim_end();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with("CEJ1|") {
                parsed.push(trimmed.to_string());
            } else {
                parsed.push(format!("CEJ1|{}", trimmed));
            }
        }
        (hdr, parsed)
    } else {
        return LogFilePruneStat {
            file: JOURNAL_FILE.to_string(),
            kind: "creativity_journal".to_string(),
            exists: true,
            before_bytes,
            after_bytes: before_bytes,
            before_lines: count_lines_norm(&text),
            after_lines: count_lines_norm(&text),
            before_records: 0,
            after_records: 0,
            dropped_records: 0,
            collapsed_bursts: 0,
            pruned: false,
        };
    };

    let before_records = blocks.len();
    if before_records <= JOURNAL_KEEP_ENTRIES && before_bytes <= JOURNAL_MAX_BYTES as u64 {
        return LogFilePruneStat {
            file: JOURNAL_FILE.to_string(),
            kind: "creativity_journal".to_string(),
            exists: true,
            before_bytes,
            after_bytes: before_bytes,
            before_lines: count_lines_norm(&text),
            after_lines: count_lines_norm(&text),
            before_records,
            after_records: before_records,
            dropped_records: 0,
            collapsed_bursts: 0,
            pruned: false,
        };
    }

    let mut start = before_records.saturating_sub(JOURNAL_KEEP_ENTRIES);
    let min_keep = JOURNAL_MIN_ENTRIES.min(before_records);
    let max_start_for_min = before_records.saturating_sub(min_keep);
    let mut bytes_est = header.len()
        + blocks[start..]
            .iter()
            .map(|b| b.len() + 2)
            .sum::<usize>();
    while bytes_est > JOURNAL_MAX_BYTES && start < max_start_for_min {
        bytes_est = bytes_est.saturating_sub(blocks[start].len() + 2);
        start += 1;
    }

    let kept = &blocks[start..];
    let after_records = kept.len();
    let dropped_records = before_records.saturating_sub(after_records);
    let mut after_text = header.trim_end().to_string();
    if !after_text.is_empty() {
        after_text.push_str("\n\n");
    }
    after_text.push_str(&kept.join("\n\n"));
    after_text.push('\n');

    finish_text_prune(
        &path,
        JOURNAL_FILE,
        "creativity_journal",
        &text,
        before_bytes,
        after_text,
        before_records,
        after_records,
        dropped_records,
        0,
        dry_run,
    )
}

fn parse_kv_token<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("{}=", key);
    for tok in line.split('|') {
        if let Some(v) = tok.strip_prefix(&prefix) {
            return Some(v);
        }
    }
    None
}

/// Prune `DEEP_CALC_PHILOSOPHY_FINDINGS.txt`, keeping stage-best / `STAGE_DONE`
/// milestones plus recent `FIND1|` records within line and byte budgets.
pub fn prune_philosophy_findings(root: &Path, dry_run: bool) -> LogFilePruneStat {
    let path = root.join(FINDINGS_FILE);
    let Some((text, before_bytes)) = read_existing(&path) else {
        return empty_stat(FINDINGS_FILE, "philosophy_findings");
    };

    let mut headers: Vec<String> = Vec::new();
    let mut records: Vec<&str> = Vec::new();
    let mut seen_rec = false;
    for line in text.lines() {
        if !seen_rec && !line.starts_with("FIND1|") {
            headers.push(line.to_string());
        } else {
            seen_rec = true;
            if !line.trim().is_empty() {
                records.push(line);
            }
        }
    }

    let before_records = records.len();
    if before_records <= FINDINGS_MAX_LINES && before_bytes <= FINDINGS_MAX_BYTES as u64 {
        return LogFilePruneStat {
            file: FINDINGS_FILE.to_string(),
            kind: "philosophy_findings".to_string(),
            exists: true,
            before_bytes,
            after_bytes: before_bytes,
            before_lines: count_lines_norm(&text),
            after_lines: count_lines_norm(&text),
            before_records,
            after_records: before_records,
            dropped_records: 0,
            collapsed_bursts: 0,
            pruned: false,
        };
    }

    let mut keep = vec![false; before_records];
    // Always keep the newest 60 records unconditionally.
    let tail_start = before_records.saturating_sub(60);
    for flag in keep.iter_mut().skip(tail_start) {
        *flag = true;
    }

    // Keep latest STAGE_DONE / CYCLE_RESET / NEW_BEST per (stage, pillar) working backwards.
    let mut seen_stage_best: HashSet<String> = HashSet::new();
    let mut kept_cnt = keep.iter().filter(|&&k| k).count();
    for (idx, line) in records.iter().enumerate().rev() {
        if keep[idx] {
            continue;
        }
        if kept_cnt >= FINDINGS_MAX_LINES {
            break;
        }
        let reason = parse_kv_token(line, "reason").unwrap_or("");
        if reason == "STAGE_DONE" || reason == "CYCLE_RESET" {
            keep[idx] = true;
            kept_cnt += 1;
        } else if reason == "NEW_BEST" {
            let stage = parse_kv_token(line, "stage").unwrap_or("");
            let pillar = parse_kv_token(line, "pillar").unwrap_or("");
            let key = format!("{}|{}", stage, pillar);
            if seen_stage_best.insert(key) {
                keep[idx] = true;
                kept_cnt += 1;
            }
        }
    }

    // Trim oldest non-tail kept lines if still above byte limit.
    let hdr_bytes: usize = headers.iter().map(|h| h.len() + 1).sum();
    let mut est_bytes = hdr_bytes
        + records
            .iter()
            .zip(keep.iter())
            .filter(|(_, &k)| k)
            .map(|(r, _)| r.len() + 1)
            .sum::<usize>();
    for idx in 0..tail_start {
        if est_bytes <= FINDINGS_MAX_BYTES {
            break;
        }
        if keep[idx] {
            keep[idx] = false;
            est_bytes = est_bytes.saturating_sub(records[idx].len() + 1);
        }
    }

    let kept_recs: Vec<String> = records
        .into_iter()
        .zip(keep.into_iter())
        .filter_map(|(r, k)| if k { Some(r.to_string()) } else { None })
        .collect();
    let after_records = kept_recs.len();
    let dropped_records = before_records.saturating_sub(after_records);
    headers.extend(kept_recs);
    let after_text = join_lines_trailing_nl(&headers);

    finish_text_prune(
        &path,
        FINDINGS_FILE,
        "philosophy_findings",
        &text,
        before_bytes,
        after_text,
        before_records,
        after_records,
        dropped_records,
        0,
        dry_run,
    )
}

/// Prune `DEEP_CALC_GOOD_RESULTS.txt` while guaranteeing zero drops of
/// `status=NEW` records and preserving highest-value/newest harvested history.
pub fn prune_good_results_log(root: &Path, dry_run: bool) -> LogFilePruneStat {
    let path = root.join(GOOD_RESULTS_FILE);
    let Some((text, before_bytes)) = read_existing(&path) else {
        return empty_stat(GOOD_RESULTS_FILE, "good_results");
    };

    let mut headers: Vec<String> = Vec::new();
    let mut records: Vec<&str> = Vec::new();
    let mut seen_rec = false;
    for line in text.lines() {
        if !seen_rec && !line.starts_with("GOOD1|") {
            headers.push(line.to_string());
        } else {
            seen_rec = true;
            if !line.trim().is_empty() {
                records.push(line);
            }
        }
    }

    let before_records = records.len();
    if before_records <= GOOD_RESULTS_MAX_RECORDS {
        return LogFilePruneStat {
            file: GOOD_RESULTS_FILE.to_string(),
            kind: "good_results".to_string(),
            exists: true,
            before_bytes,
            after_bytes: before_bytes,
            before_lines: count_lines_norm(&text),
            after_lines: count_lines_norm(&text),
            before_records,
            after_records: before_records,
            dropped_records: 0,
            collapsed_bursts: 0,
            pruned: false,
        };
    }

    let mut keep = vec![false; before_records];
    let mut kept_cnt = 0usize;
    let mut harvested_indices: Vec<(usize, f64)> = Vec::new();

    for (idx, line) in records.iter().enumerate() {
        let status = parse_kv_token(line, "status").unwrap_or("NEW");
        if status.eq_ignore_ascii_case("NEW") {
            keep[idx] = true;
            kept_cnt += 1;
        } else {
            let score = parse_kv_token(line, "score")
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0);
            harvested_indices.push((idx, score));
        }
    }

    let budget_for_harvested = GOOD_RESULTS_MAX_RECORDS
        .saturating_sub(kept_cnt)
        .max(GOOD_RESULTS_MIN_HARVESTED_TAIL.min(harvested_indices.len()));

    // First reserve half of harvested budget for the newest tail (preserves monotonic max id).
    let tail_quota = (budget_for_harvested / 2).max(1.min(harvested_indices.len()));
    let mut remaining_harvested = budget_for_harvested;
    for &(idx, _) in harvested_indices.iter().rev().take(tail_quota) {
        if !keep[idx] {
            keep[idx] = true;
            remaining_harvested = remaining_harvested.saturating_sub(1);
        }
    }

    // Fill the remainder with highest-score harvested breakthroughs.
    if remaining_harvested > 0 {
        harvested_indices.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.0.cmp(&a.0))
        });
        for &(idx, _) in &harvested_indices {
            if remaining_harvested == 0 {
                break;
            }
            if !keep[idx] {
                keep[idx] = true;
                remaining_harvested -= 1;
            }
        }
    }

    let kept_recs: Vec<String> = records
        .into_iter()
        .zip(keep.into_iter())
        .filter_map(|(r, k)| if k { Some(r.to_string()) } else { None })
        .collect();
    let after_records = kept_recs.len();
    let dropped_records = before_records.saturating_sub(after_records);
    headers.extend(kept_recs);
    let after_text = join_lines_trailing_nl(&headers);

    finish_text_prune(
        &path,
        GOOD_RESULTS_FILE,
        "good_results",
        &text,
        before_bytes,
        after_text,
        before_records,
        after_records,
        dropped_records,
        0,
        dry_run,
    )
}

/// Prune `DEEP_CALC_ROLLING_LEDGER.txt` while retaining banner header and latest tail.
pub fn prune_rolling_ledger(root: &Path, dry_run: bool) -> LogFilePruneStat {
    let path = root.join(ROLLING_LEDGER_FILE);
    let Some((text, before_bytes)) = read_existing(&path) else {
        return empty_stat(ROLLING_LEDGER_FILE, "rolling_ledger");
    };

    let mut headers: Vec<String> = Vec::new();
    let mut events: Vec<&str> = Vec::new();
    let mut seen_event = false;
    for line in text.lines() {
        if !seen_event
            && !line.starts_with("WAKEUP|")
            && !line.starts_with("ROLL")
            && !line.starts_with("WORK_")
            && !line.starts_with("ALPHA_EVOLVE_")
            && !line.starts_with("LM4_")
        {
            headers.push(line.to_string());
        } else {
            seen_event = true;
            if !line.trim().is_empty() {
                events.push(line);
            }
        }
    }

    let before_records = events.len();
    if before_records <= ROLLING_LEDGER_MAX_LINES && before_bytes <= ROLLING_LEDGER_MAX_BYTES as u64 {
        return LogFilePruneStat {
            file: ROLLING_LEDGER_FILE.to_string(),
            kind: "rolling_ledger".to_string(),
            exists: true,
            before_bytes,
            after_bytes: before_bytes,
            before_lines: count_lines_norm(&text),
            after_lines: count_lines_norm(&text),
            before_records,
            after_records: before_records,
            dropped_records: 0,
            collapsed_bursts: 0,
            pruned: false,
        };
    }

    let mut keep = vec![false; before_records];
    let tail_start = before_records.saturating_sub(ROLLING_LEDGER_MAX_LINES);
    for flag in keep.iter_mut().skip(tail_start) {
        *flag = true;
    }

    let hdr_bytes: usize = headers.iter().map(|s| s.len() + 1).sum();
    let mut est_bytes = hdr_bytes
        + events
            .iter()
            .zip(keep.iter())
            .filter(|(_, &k)| k)
            .map(|(e, _)| e.len() + 1)
            .sum::<usize>();
    let min_tail = 20usize.min(before_records);
    let trim_end = before_records.saturating_sub(min_tail);
    for idx in 0..trim_end {
        if est_bytes <= ROLLING_LEDGER_MAX_BYTES {
            break;
        }
        if keep[idx] {
            keep[idx] = false;
            est_bytes = est_bytes.saturating_sub(events[idx].len() + 1);
        }
    }

    let kept_events: Vec<String> = events
        .into_iter()
        .zip(keep.into_iter())
        .filter_map(|(e, k)| if k { Some(e.to_string()) } else { None })
        .collect();
    let after_records = kept_events.len();
    let dropped_records = before_records.saturating_sub(after_records);
    headers.extend(kept_events);
    let after_text = join_lines_trailing_nl(&headers);

    finish_text_prune(
        &path,
        ROLLING_LEDGER_FILE,
        "rolling_ledger",
        &text,
        before_bytes,
        after_text,
        before_records,
        after_records,
        dropped_records,
        0,
        dry_run,
    )
}

/// Prune a plain line-oriented log file (`deep_calc.log`, `sae_updater.log`) to
/// the newest lines fitting within `max_lines` and `max_bytes`.
pub fn prune_plain_tail_log(
    root: &Path,
    file_name: &str,
    kind: &str,
    max_lines: usize,
    max_bytes: usize,
    dry_run: bool,
) -> LogFilePruneStat {
    let path = root.join(file_name);
    let Some((text, before_bytes)) = read_existing(&path) else {
        return empty_stat(file_name, kind);
    };

    let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
    let before_records = lines.len();
    if before_records <= max_lines && before_bytes <= max_bytes as u64 {
        return LogFilePruneStat {
            file: file_name.to_string(),
            kind: kind.to_string(),
            exists: true,
            before_bytes,
            after_bytes: before_bytes,
            before_lines: count_lines_norm(&text),
            after_lines: count_lines_norm(&text),
            before_records,
            after_records: before_records,
            dropped_records: 0,
            collapsed_bursts: 0,
            pruned: false,
        };
    }

    let mut start = before_records.saturating_sub(max_lines);
    let mut est_bytes: usize = lines[start..].iter().map(|l| l.len() + 1).sum();
    let min_keep = 16usize.min(before_records);
    let max_start = before_records.saturating_sub(min_keep);
    while est_bytes > max_bytes && start < max_start {
        est_bytes = est_bytes.saturating_sub(lines[start].len() + 1);
        start += 1;
    }

    let kept: Vec<String> = lines[start..].iter().map(|s| (*s).to_string()).collect();
    let after_records = kept.len();
    let dropped_records = before_records.saturating_sub(after_records);
    let after_text = join_lines_trailing_nl(&kept);

    finish_text_prune(
        &path,
        file_name,
        kind,
        &text,
        before_bytes,
        after_text,
        before_records,
        after_records,
        dropped_records,
        0,
        dry_run,
    )
}

/// Prune `DEEP_CALC_BUG_FIXES.txt` or `DEEP_CALC_ARCH_UPGRADES.txt` while
/// preserving every `OPEN` record and header/hub metadata intact.
pub fn prune_resolved_ledger(
    root: &Path,
    file_name: &str,
    kind: &str,
    record_prefix: &str,
    open_token: &str,
    max_resolved: usize,
    dry_run: bool,
) -> LogFilePruneStat {
    let path = root.join(file_name);
    let Some((text, before_bytes)) = read_existing(&path) else {
        return empty_stat(file_name, kind);
    };

    let prefix_bar = format!("{}|", record_prefix);
    let mut headers: Vec<String> = Vec::new();
    let mut hubs: Vec<String> = Vec::new();
    let mut records: Vec<&str> = Vec::new();
    for line in text.lines() {
        if line.starts_with(&prefix_bar) {
            records.push(line);
        } else if line.starts_with("HUB|") {
            hubs.push(line.to_string());
        } else if !line.trim().is_empty() {
            headers.push(line.to_string());
        }
    }

    let before_records = records.len();
    let mut open_recs: Vec<String> = Vec::new();
    let mut done_recs: Vec<String> = Vec::new();
    for line in records {
        let status = line.split('|').nth(2).unwrap_or(open_token);
        if status.eq_ignore_ascii_case(open_token) {
            open_recs.push(line.to_string());
        } else {
            done_recs.push(line.to_string());
        }
    }

    if done_recs.len() <= max_resolved && hubs.len() <= 16 {
        return LogFilePruneStat {
            file: file_name.to_string(),
            kind: kind.to_string(),
            exists: true,
            before_bytes,
            after_bytes: before_bytes,
            before_lines: count_lines_norm(&text),
            after_lines: count_lines_norm(&text),
            before_records,
            after_records: before_records,
            dropped_records: 0,
            collapsed_bursts: 0,
            pruned: false,
        };
    }

    let kept_done_start = done_recs.len().saturating_sub(max_resolved);
    let dropped_records = kept_done_start;
    let kept_done = &done_recs[kept_done_start..];
    let after_records = open_recs.len() + kept_done.len();

    let kept_hub_start = hubs.len().saturating_sub(16);
    let mut out_lines = headers;
    out_lines.extend(hubs.into_iter().skip(kept_hub_start));
    out_lines.extend(open_recs);
    out_lines.extend(kept_done.iter().cloned());
    let after_text = join_lines_trailing_nl(&out_lines);

    finish_text_prune(
        &path,
        file_name,
        kind,
        &text,
        before_bytes,
        after_text,
        before_records,
        after_records,
        dropped_records,
        0,
        dry_run,
    )
}

/// Write-time threshold check for `CREATIVITY_ECCENTRICITY_JOURNAL.txt`.
pub fn prune_journal_if_oversize(root: &Path) -> Option<LogFilePruneStat> {
    let md = fs::metadata(root.join(JOURNAL_FILE)).ok()?;
    if md.len() > JOURNAL_MAX_BYTES as u64 {
        let stat = prune_creativity_journal(root, false);
        if stat.pruned {
            return Some(stat);
        }
    }
    None
}

/// Write-time threshold check for `DEEP_CALC_PHILOSOPHY_FINDINGS.txt`.
pub fn prune_findings_if_oversize(root: &Path) -> Option<LogFilePruneStat> {
    let md = fs::metadata(root.join(FINDINGS_FILE)).ok()?;
    if md.len() > FINDINGS_MAX_BYTES as u64 {
        let stat = prune_philosophy_findings(root, false);
        if stat.pruned {
            return Some(stat);
        }
    }
    None
}

/// Write-time tail trim helper for any standalone plain log file.
pub fn prune_plain_log_if_oversize(path: &Path, max_lines: usize, max_bytes: usize) -> bool {
    let Ok(md) = fs::metadata(path) else {
        return false;
    };
    if md.len() <= max_bytes as u64 {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    prune_plain_tail_log(parent, name, "plain_log", max_lines, max_bytes, false).pruned
}

fn proposal_track_prefix(fname: &str) -> &str {
    let stem = fname.strip_suffix(".md").unwrap_or(fname);
    if let Some(pos) = stem.rfind("_w") {
        let rest = &stem[pos + 2..];
        if rest.starts_with(|c: char| c.is_ascii_digit()) {
            return &stem[..pos];
        }
    }
    "other"
}

fn collect_protected_proposal_names(root: &Path) -> HashSet<String> {
    let mut out = HashSet::new();
    let Some(text) = read_text_lossy(&root.join("DEEP_CALC_ALPHA_EVOLVE.txt")) else {
        return out;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("TRACK|") {
            for kv in rest.split('|') {
                if let Some(p) = kv.strip_prefix("proposal=") {
                    let trimmed = p.trim();
                    if !trimmed.is_empty() {
                        if let Some(name) = Path::new(trimmed).file_name().and_then(|s| s.to_str()) {
                            out.insert(name.to_string());
                        }
                    }
                }
            }
        }
    }
    out
}

/// Prunes older AlphaEvolve proposal markdown blueprints under `target/alpha_evolve/proposals`
/// while preserving active/referenced proposals in `DEEP_CALC_ALPHA_EVOLVE.txt` and up to
/// `ALPHA_EVOLVE_MAX_PROPOSALS_PER_TRACK` newest files per track.
pub fn prune_alpha_evolve_proposals(root: &Path, dry_run: bool) -> LogFilePruneStat {
    let dir = root.join(ALPHA_EVOLVE_PROPOSALS_DIR);
    let Ok(rd) = fs::read_dir(&dir) else {
        return empty_stat(ALPHA_EVOLVE_PROPOSALS_DIR, "alpha_evolve_proposals");
    };
    let protected = collect_protected_proposal_names(root);
    let mut items: Vec<(String, String, u64, u64, std::path::PathBuf)> = Vec::new();
    let mut before_bytes = 0u64;
    for ent in rd.flatten() {
        let p = ent.path();
        if p.extension().and_then(|s| s.to_str()) != Some("md") {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|s| s.to_str()).map(String::from) else {
            continue;
        };
        let md = match ent.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        let len = md.len();
        before_bytes += len;
        let mtime = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let track = proposal_track_prefix(&fname).to_string();
        items.push((track, fname, mtime, len, p));
    }
    if items.is_empty() {
        return empty_stat(ALPHA_EVOLVE_PROPOSALS_DIR, "alpha_evolve_proposals");
    }

    let before_records = items.len();
    // Sort newest-first across all items so tie-breaking favors newer runs & higher candidate numbers.
    items.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.cmp(&a.1)));

    let mut per_track_kept: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut keep_flags = vec![false; items.len()];
    for (idx, (track, fname, _, _, _)) in items.iter().enumerate() {
        let is_prot = protected.contains(fname);
        let cnt = per_track_kept.entry(track.clone()).or_insert(0);
        if is_prot || *cnt < ALPHA_EVOLVE_MAX_PROPOSALS_PER_TRACK {
            keep_flags[idx] = true;
            *cnt += 1;
        }
    }

    let mut after_records = keep_flags.iter().filter(|&&k| k).count();
    let mut after_bytes: u64 = items
        .iter()
        .zip(keep_flags.iter())
        .filter_map(|(it, &k)| if k { Some(it.3) } else { None })
        .sum();

    // Enforce global count and byte caps from oldest unprotected kept entry upward.
    if after_records > ALPHA_EVOLVE_MAX_PROPOSALS_TOTAL
        || after_bytes > ALPHA_EVOLVE_MAX_PROPOSALS_BYTES as u64
    {
        for idx in (0..items.len()).rev() {
            if after_records <= ALPHA_EVOLVE_MAX_PROPOSALS_TOTAL
                && after_bytes <= ALPHA_EVOLVE_MAX_PROPOSALS_BYTES as u64
            {
                break;
            }
            if keep_flags[idx] && !protected.contains(&items[idx].1) {
                keep_flags[idx] = false;
                after_records -= 1;
                after_bytes = after_bytes.saturating_sub(items[idx].3);
            }
        }
    }

    let mut dropped_records = 0usize;
    for (it, &k) in items.iter().zip(keep_flags.iter()) {
        if !k {
            dropped_records += 1;
            if !dry_run {
                let _ = fs::remove_file(&it.4);
            }
        }
    }

    LogFilePruneStat {
        file: ALPHA_EVOLVE_PROPOSALS_DIR.to_string(),
        kind: "alpha_evolve_proposals".to_string(),
        exists: true,
        before_bytes,
        after_bytes: if dropped_records > 0 { after_bytes } else { before_bytes },
        before_lines: before_records,
        after_lines: after_records,
        before_records,
        after_records,
        dropped_records,
        collapsed_bursts: 0,
        pruned: dropped_records > 0,
    }
}

/// Prunes `DEEP_CALC_SOTA_RESEARCH_LOG.txt` to <= 7 recent daily blocks and <= 20 KB while
/// preserving its `SOTA1|` / `GUIDANCE|` header.
pub fn prune_sota_research_log(root: &Path, dry_run: bool) -> LogFilePruneStat {
    let path = root.join(SOTA_RESEARCH_LOG_FILE);
    let Some((before_text, before_bytes)) = read_existing(&path) else {
        return empty_stat(SOTA_RESEARCH_LOG_FILE, "sota_research_log");
    };
    let mut header_lines: Vec<String> = Vec::new();
    let mut blocks: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut in_blocks = false;
    for l in before_text.lines() {
        let tr = l.trim();
        if tr.starts_with("=== DAILY SOTA RESEARCH:") {
            in_blocks = true;
            if !cur.is_empty() {
                blocks.push(cur);
                cur = Vec::new();
            }
            cur.push(l.trim_end().to_string());
        } else if in_blocks {
            cur.push(l.trim_end().to_string());
        } else {
            header_lines.push(l.trim_end().to_string());
        }
    }
    if !cur.is_empty() {
        blocks.push(cur);
    }
    let before_records = blocks.len();
    let mut dropped = 0usize;
    while blocks.len() > 5 {
        blocks.remove(0);
        dropped += 1;
    }
    let build_text = |hdr: &[String], blks: &[Vec<String>]| -> String {
        let mut all = hdr.to_vec();
        for (bi, b) in blks.iter().enumerate() {
            if bi > 0 {
                all.push("----------------------------------------------------------------------------".into());
            }
            for l in b {
                if !l.starts_with("---") {
                    all.push(l.clone());
                }
            }
        }
        join_lines_trailing_nl(&all)
    };
    let mut after_text = build_text(&header_lines, &blocks);
    while blocks.len() > 1 && after_text.len() > 12 * 1024 {
        blocks.remove(0);
        dropped += 1;
        after_text = build_text(&header_lines, &blocks);
    }
    let after_records = blocks.len();
    finish_text_prune(
        &path,
        SOTA_RESEARCH_LOG_FILE,
        "sota_research_log",
        &before_text,
        before_bytes,
        after_text,
        before_records,
        after_records,
        dropped,
        0,
        dry_run,
    )
}

/// Reclaims stale `DEEP_CALC_*.tmp.*` atomic staging orphan files left by crashed/killed PIDs.
pub fn prune_orphan_temp_files_min_age(
    root: &Path,
    min_age_secs: u64,
    dry_run: bool,
) -> LogFilePruneStat {
    let mut before_bytes = 0u64;
    let mut dropped = 0usize;
    if let Ok(rd) = fs::read_dir(root) {
        let now_t = std::time::SystemTime::now();
        for ent in rd.flatten() {
            let Some(nm) = ent.file_name().to_str().map(str::to_string) else {
                continue;
            };
            if nm.starts_with("DEEP_CALC_") && nm.contains(".tmp.") {
                let stale = ent
                    .metadata()
                    .ok()
                    .and_then(|md| {
                        let len = md.len();
                        let age = md
                            .modified()
                            .ok()
                            .and_then(|mt| now_t.duration_since(mt).ok())
                            .map(|d| d.as_secs())
                            .unwrap_or(120);
                        Some((len, age >= min_age_secs))
                    });
                if let Some((len, is_stale)) = stale {
                    if is_stale {
                        before_bytes = before_bytes.saturating_add(len);
                        dropped += 1;
                        if !dry_run {
                            let _ = fs::remove_file(ent.path());
                        }
                    }
                }
            }
        }
    }
    let after_bytes = if dry_run { before_bytes } else { 0 };
    LogFilePruneStat {
        file: "DEEP_CALC_*.tmp.*".to_string(),
        kind: "orphan_tmp".to_string(),
        exists: dropped > 0,
        before_bytes,
        after_bytes,
        before_lines: dropped,
        after_lines: if dry_run { dropped } else { 0 },
        before_records: dropped,
        after_records: if dry_run { dropped } else { 0 },
        dropped_records: if dry_run { 0 } else { dropped },
        collapsed_bursts: 0,
        pruned: !dry_run && dropped > 0,
    }
}

pub fn prune_orphan_temp_files(root: &Path, dry_run: bool) -> LogFilePruneStat {
    prune_orphan_temp_files_min_age(root, 60, dry_run)
}

/// Measures total `sc_top_runs_deep_calc` workspace storage `(text_bytes, bin_bytes, total_bytes)`.
pub fn total_deep_calc_storage_bytes(root: &Path) -> (u64, u64, u64) {
    let mut text_b = 0u64;
    let mut bin_b = 0u64;
    if let Ok(rd) = fs::read_dir(root) {
        for ent in rd.flatten() {
            let Some(nm) = ent.file_name().to_str().map(str::to_string) else {
                continue;
            };
            let is_dc = nm.starts_with("DEEP_CALC_")
                || nm == PROGRESS_LOG_FILE
                || nm == JOURNAL_FILE
                || nm == DEEP_CALC_LOG_FILE;
            if !is_dc {
                continue;
            }
            if let Ok(md) = ent.metadata() {
                if md.is_file() {
                    let len = md.len();
                    if nm.ends_with(".bin") || nm.contains(".bin.") {
                        bin_b = bin_b.saturating_add(len);
                    } else {
                        text_b = text_b.saturating_add(len);
                    }
                }
            }
        }
    }
    (text_b, bin_b, text_b.saturating_add(bin_b))
}

/// Compute total current byte footprint across all governed log/ledger files and proposals.
pub fn total_governed_log_bytes(root: &Path) -> u64 {
    let files = [
        PROGRESS_LOG_FILE,
        JOURNAL_FILE,
        FINDINGS_FILE,
        GOOD_RESULTS_FILE,
        ROLLING_LEDGER_FILE,
        DEEP_CALC_LOG_FILE,
        SAE_UPDATER_LOG_FILE,
        BUG_FIXES_FILE,
        ARCH_UPGRADES_FILE,
        SOTA_RESEARCH_LOG_FILE,
    ];
    let mut sum: u64 = files
        .iter()
        .filter_map(|f| fs::metadata(root.join(f)).ok().map(|m| m.len()))
        .sum();
    if let Ok(rd) = fs::read_dir(root.join(ALPHA_EVOLVE_PROPOSALS_DIR)) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) == Some("md") {
                if let Ok(md) = ent.metadata() {
                    sum = sum.saturating_add(md.len());
                }
            }
        }
    }
    sum
}

/// Run full unified pruning (or dry-run measurement) across all governed log/journal/ledger/proposal targets.
pub fn prune_all_logs(root: &Path, dry_run: bool) -> FullLogPruneReport {
    let ts = now_secs();
    let files = vec![
        prune_progress_log(root, dry_run),
        prune_creativity_journal(root, dry_run),
        prune_philosophy_findings(root, dry_run),
        prune_good_results_log(root, dry_run),
        prune_rolling_ledger(root, dry_run),
        prune_plain_tail_log(
            root,
            DEEP_CALC_LOG_FILE,
            "deep_calc_log",
            PLAIN_LOG_MAX_LINES,
            PLAIN_LOG_MAX_BYTES,
            dry_run,
        ),
        prune_plain_tail_log(
            root,
            SAE_UPDATER_LOG_FILE,
            "sae_updater_log",
            PLAIN_LOG_MAX_LINES,
            PLAIN_LOG_MAX_BYTES,
            dry_run,
        ),
        prune_resolved_ledger(
            root,
            BUG_FIXES_FILE,
            "bug_fixes",
            "BUG",
            "OPEN",
            RESOLVED_LEDGER_MAX_DONE,
            dry_run,
        ),
        prune_resolved_ledger(
            root,
            ARCH_UPGRADES_FILE,
            "arch_upgrades",
            "ARCH",
            "OPEN",
            RESOLVED_LEDGER_MAX_DONE,
            dry_run,
        ),
        prune_sota_research_log(root, dry_run),
        prune_alpha_evolve_proposals(root, dry_run),
        prune_orphan_temp_files(root, dry_run),
    ];

    let total_before_bytes: u64 = files.iter().map(|f| f.before_bytes).sum();
    let total_after_bytes: u64 = files.iter().map(|f| f.after_bytes).sum();
    let total_reclaimed_bytes = total_before_bytes.saturating_sub(total_after_bytes);
    let total_dropped_records: usize = files.iter().map(|f| f.dropped_records).sum();
    let total_collapsed_bursts: usize = files.iter().map(|f| f.collapsed_bursts).sum();
    let files_pruned = files.iter().filter(|f| f.pruned).count();
    let total_targets = files.len();

    let summary_line = format!(
        "LOG_PRUNE|ts={}|dry_run={}|files={}/{}|before_kb={:.1}|after_kb={:.1}|reclaimed_kb={:.1}|dropped={}|collapsed={}",
        ts,
        dry_run,
        files_pruned,
        total_targets,
        total_before_bytes as f64 / 1024.0,
        total_after_bytes as f64 / 1024.0,
        total_reclaimed_bytes as f64 / 1024.0,
        total_dropped_records,
        total_collapsed_bursts
    );

    FullLogPruneReport {
        ts,
        dry_run,
        total_before_bytes,
        total_after_bytes,
        total_reclaimed_bytes,
        total_dropped_records,
        total_collapsed_bursts,
        files_pruned,
        files,
        summary_line,
    }
}

pub fn format_log_prune_compact(rep: &FullLogPruneReport) -> String {
    format!(
        "log_prune(dry={},pruned={}/{},before={:.1}KB,after={:.1}KB,reclaimed={:.1}KB,dropped={},bursts={})",
        rep.dry_run,
        rep.files_pruned,
        rep.files.len(),
        rep.total_before_bytes as f64 / 1024.0,
        rep.total_after_bytes as f64 / 1024.0,
        rep.total_reclaimed_bytes as f64 / 1024.0,
        rep.total_dropped_records,
        rep.total_collapsed_bursts
    )
}

//! Plain-Text Weekly Advances Digest Generator for `sc_top_runs_deep_calc` & SAE Library Front-End.
//!
//! Distills key verified advances across AlphaEvolve tracks, Multi-Week Opt Missions
//! (`DEEP_CALC_GOOD_RESULTS.txt`), Bug Hunt, Architectural Upgrades, 8-Brain AlphaZero,
//! and the Live Knowledge Base (`DEEP_CALC_KB.txt`) into a single plain-text message
//! (`DEEP_CALC_WEEKLY_UPDATE.txt`) that atomically replaces the previous week's message
//! both in the workspace root and in the user's SAE library (`%USERPROFILE%\sae_lib`).
//!
//! Pure Rust (`std`-only), zero external crates, zero network APIs, cycle-free leaf dependencies.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::deep_alpha_evolve::{load_or_seed_alpha_evolve, ALPHA_EVOLVE_FILE};
use crate::deep_arch_audit::read_arch_audit_summary;
use crate::deep_brains::read_brains_summary;
use crate::deep_bug_hunt::read_bug_hunt_summary;
pub use stackc::deep_io::{format_utc_datetime, resolve_sae_lib_dir_for_digest};
use stackc::deep_io::{now_secs, read_text_lossy, write_atomic_str};
use crate::deep_opt_missions::{read_good_results, GoodResult};
use crate::eccentricity_journal::load_or_seed_campaign;

pub use stackc::deep_io::WEEKLY_UPDATE_FILE;
pub const WEEKLY_WINDOW_SECS: u64 = 7 * 24 * 3600;
const DIGEST_MAX_COL: usize = 76;

#[derive(Clone, Debug, Default)]
pub struct WeeklyDigestSummary {
    pub exists: bool,
    pub path: String,
    pub sae_lib_path: String,
    pub week_gen: usize,
    pub cycle_id: usize,
    pub generated_epoch: u64,
    pub generated_utc: String,
    pub headline: String,
    pub advances_count: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug, Default)]
struct KbDigestSnapshot {
    cycle_id: usize,
    engine_line: String,
    hyperfocal_line: String,
    fiber_line: String,
    sae_line: String,
    solver_line: String,
    msop_line: String,
    plan_lines: Vec<String>,
}

fn wrap_plain(prefix: &str, text: &str, max_col: usize) -> Vec<String> {
    let indent = " ".repeat(prefix.chars().count());
    let limit = max_col.max(prefix.chars().count() + 16);
    let mut lines = Vec::new();
    let mut cur = prefix.to_string();
    let mut cur_len = prefix.chars().count();
    let mut first_word = true;

    for word in text.split_whitespace() {
        let wlen = word.chars().count();
        if first_word {
            cur.push_str(word);
            cur_len += wlen;
            first_word = false;
        } else if cur_len + 1 + wlen <= limit {
            cur.push(' ');
            cur.push_str(word);
            cur_len += 1 + wlen;
        } else {
            lines.push(cur);
            cur = format!("{}{}", indent, word);
            cur_len = indent.chars().count() + wlen;
        }
    }
    if first_word || !cur.trim().is_empty() {
        lines.push(cur);
    }
    lines
}

fn push_wrapped(out: &mut Vec<String>, prefix: &str, text: &str) {
    for l in wrap_plain(prefix, text, DIGEST_MAX_COL) {
        out.push(l);
    }
}

fn read_kb_digest_snapshot(workspace: &Path) -> KbDigestSnapshot {
    let mut snap = KbDigestSnapshot::default();
    let Some(txt) = read_text_lossy(&workspace.join("DEEP_CALC_KB.txt")) else {
        return snap;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("DCKB1|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    if k == "cycle" {
                        snap.cycle_id = v.parse().unwrap_or(0);
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("ENGINE|") {
            snap.engine_line = rest.to_string();
        } else if let Some(rest) = line.strip_prefix("HYPERFOCAL|") {
            snap.hyperfocal_line = rest.to_string();
        } else if let Some(rest) = line.strip_prefix("FIBER|") {
            snap.fiber_line = rest.to_string();
        } else if let Some(rest) = line.strip_prefix("SAE|") {
            snap.sae_line = rest.to_string();
        } else if let Some(rest) = line.strip_prefix("SOLVER|") {
            snap.solver_line = rest.to_string();
        } else if let Some(rest) = line.strip_prefix("MSOP|") {
            snap.msop_line = rest.to_string();
        } else if let Some(rest) = line.strip_prefix("PLAN|") {
            snap.plan_lines.push(rest.to_string());
        }
    }
    snap
}

fn kb_kv(line: &str, key: &str) -> String {
    for part in line.split('|') {
        if let Some((k, v)) = part.split_once('=') {
            if k.trim() == key {
                return v.trim().to_string();
            }
        }
    }
    String::new()
}

fn friendly_track_title(id: &str) -> &'static str {
    match id {
        "evo_ecstatica_real_gfx_phys" => "EcstaticaHF Real Graphics & Physics",
        "evo_arch_monolith_decomp" => "Architecture Monolith Decomposition",
        "evo_arch_boilerplate_dedup" => "Shared Helper Consolidation",
        "evo_ecstatica_simd_tile_sched" => "SIMD Tile & Quadrant Scheduling",
        _ => "Codebase Evolution Track",
    }
}

fn strip_proposal_tag(s: &str) -> String {
    if let Some(pos) = s.find(" (target/") {
        return s[..pos].trim().to_string();
    }
    s.trim().to_string()
}

fn clean_finding_summary(s: &str) -> String {
    let mut out = s.trim().to_string();
    for prefix in ["[OFFLINE_EVOLVE] ", "[qwen2.5-coder:3b] ", "[qwen2.5-coder:7b] "] {
        if let Some(rest) = out.strip_prefix(prefix) {
            out = rest.trim().to_string();
        }
    }
    if let Some(pos) = out.find(";brain_eccentricity") {
        out.truncate(pos);
    }
    if out.chars().count() > 130 {
        let mut cut: String = out.chars().take(127).collect();
        cut.push_str("...");
        return cut;
    }
    out
}

fn pick_weekly_good_results(workspace: &Path, now_s: u64) -> Vec<GoodResult> {
    let all = read_good_results(workspace, false, 200);
    if all.is_empty() {
        return Vec::new();
    }
    let cutoff = now_s.saturating_sub(WEEKLY_WINDOW_SECS);
    let recent: Vec<GoodResult> = all
        .iter()
        .filter(|r| r.ts >= cutoff || all.iter().all(|x| x.ts < cutoff))
        .cloned()
        .collect();

    // Deduplicate by (mission, target), keeping the highest improvement_pct then highest score.
    let mut best_map: BTreeMap<(String, String), GoodResult> = BTreeMap::new();
    for r in recent {
        let key = (r.mission.clone(), r.target.clone());
        let replace = match best_map.get(&key) {
            None => true,
            Some(prev) => {
                (r.improvement_pct > prev.improvement_pct + 1e-6)
                    || ((r.improvement_pct - prev.improvement_pct).abs() <= 1e-6
                        && r.gain_score > prev.gain_score)
            }
        };
        if replace {
            best_map.insert(key, r);
        }
    }

    let mut chosen: Vec<GoodResult> = best_map.into_values().collect();
    chosen.sort_by(|a, b| {
        b.improvement_pct
            .total_cmp(&a.improvement_pct)
            .then_with(|| b.gain_score.total_cmp(&a.gain_score))
            .then_with(|| b.ts.cmp(&a.ts))
    });
    chosen.truncate(5);
    chosen
}

fn parse_digest_header(txt: &str) -> (usize, usize, u64, String, String, usize) {
    let mut week_gen = 0usize;
    let mut cycle_id = 0usize;
    let mut epoch = 0u64;
    let mut utc = String::new();
    let mut headline = String::new();
    let mut advances_count = 0usize;

    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("WEEKLY UPDATE — WEEK ") {
            let parts: Vec<&str> = rest.split('|').map(str::trim).collect();
            if let Some(w) = parts.first() {
                week_gen = w.parse().unwrap_or(0);
            }
            for p in &parts[1..] {
                if let Some(g) = p.strip_prefix("Generated:") {
                    utc = g.trim().to_string();
                } else if let Some(c) = p.strip_prefix("Cycle #") {
                    cycle_id = c.trim().parse().unwrap_or(0);
                }
            }
        } else if let Some(h) = tr.strip_prefix("HEADLINE:") {
            headline = h.trim().to_string();
        } else if let Some(m) = tr.strip_prefix("META:") {
            for kv in m.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k.trim() {
                        "epoch" => epoch = v.trim().parse().unwrap_or(0),
                        "advances" => advances_count = v.trim().parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        }
    }
    (week_gen, cycle_id, epoch, utc, headline, advances_count)
}

/// Generates a fresh plain-text Weekly Update Message (`DEEP_CALC_WEEKLY_UPDATE.txt`)
/// summarizing the week's key advances, atomically replacing any previous message in
/// both `workspace` and `sae_lib`.
pub fn generate_weekly_digest(
    workspace: &Path,
    sae_lib_override: Option<&Path>,
    now_s: u64,
) -> Result<WeeklyDigestSummary, String> {
    let ae = load_or_seed_alpha_evolve(workspace);
    let kb = read_kb_digest_snapshot(workspace);
    let bug_sum = read_bug_hunt_summary(workspace);
    let arch_sum = read_arch_audit_summary(workspace);
    let brains = read_brains_summary(workspace);
    let camp = load_or_seed_campaign(workspace);
    let top_good = pick_weekly_good_results(workspace, now_s);
    let utf_stamp = format_utc_datetime(now_s);

    // Build headline highlighting the strongest measured breakthroughs.
    let top_evo = ae.tracks.iter().max_by(|a, b| {
        let ga = a.best_score - a.baseline_score;
        let gb = b.best_score - b.baseline_score;
        ga.total_cmp(&gb)
    });
    let headline = if let Some(best_t) = top_evo {
        let gain_pct = if best_t.baseline_score > 0.0 {
            ((best_t.best_score - best_t.baseline_score) / best_t.baseline_score) * 100.0
        } else {
            0.0
        };
        let eng_speed = kb_kv(&kb.engine_line, "speedup");
        let eng_tile = kb_kv(&kb.engine_line, "max_tile");
        let mut parts = vec![format!(
            "{} reached {:.2} ({:+.1}%)",
            friendly_track_title(&best_t.id),
            best_t.best_score,
            gain_pct
        )];
        if !eng_speed.is_empty() && !eng_tile.is_empty() {
            parts.push(format!("Engine {} ({} max tile)", eng_speed, eng_tile));
        }
        if bug_sum.exists {
            parts.push(format!(
                "{} bugs open ({} fixed)",
                bug_sum.open_total, bug_sum.fixed_total
            ));
        }
        parts.join("; ")
    } else {
        format!(
            "Week {} summary ready ({} verified discoveries).",
            ae.week_gen, camp.total_discoveries
        )
    };

    let mut lines: Vec<String> = Vec::new();
    lines.push("============================================================================".into());
    lines.push(format!(
        "WEEKLY UPDATE — WEEK {}  |  Generated: {}  |  Cycle #{}",
        ae.week_gen, utf_stamp, kb.cycle_id
    ));
    lines.push("============================================================================".into());
    push_wrapped(&mut lines, "HEADLINE: ", &headline);
    lines.push(String::new());

    // Section 1: Key Advances
    lines.push("[1] THIS WEEK'S KEY ADVANCES".into());
    lines.push("----------------------------------------------------------------------------".into());

    let mut advances_count = 0usize;
    for t in &ae.tracks {
        let delta = t.best_score - t.baseline_score;
        let gain_pct = if t.baseline_score > 0.0 {
            (delta / t.baseline_score) * 100.0
        } else {
            0.0
        };
        let detail = clean_finding_summary(&t.best_summary);
        let msg = format!(
            "{}: score {:.2} -> {:.2} ({:+.1}%), {}/{} weekly units ({} verified gains). {}",
            friendly_track_title(&t.id),
            t.baseline_score,
            t.best_score,
            gain_pct,
            t.runs_this_week,
            t.weekly_target_units,
            t.verified_gains,
            detail
        );
        push_wrapped(&mut lines, "  * ", &msg);
        advances_count += 1;
    }

    if !top_good.is_empty() {
        lines.push(String::new());
        lines.push("  Top Verified Breakthroughs Recorded This Week:".into());
        for g in &top_good {
            let act = strip_proposal_tag(&g.action);
            let fnd = clean_finding_summary(&g.finding);
            let msg = format!(
                "[{}] {} (+{:.1}% | score {:.1}): {} — {}",
                g.subsystem, g.target, g.improvement_pct, g.gain_score, act, fnd
            );
            push_wrapped(&mut lines, "  - ", &msg);
            advances_count += 1;
        }
    }

    lines.push(String::new());
    if bug_sum.exists || arch_sum.exists {
        let health_msg = format!(
            "Codebase Quality & Architecture: {} open bugs ({} fixed across {} files scanned); architecture health {}/100 ({} upgraded, {} dependency cycles, top next target: {}).",
            bug_sum.open_total,
            bug_sum.fixed_total,
            bug_sum.files_scanned.max(arch_sum.files_scanned),
            arch_sum.arch_health,
            arch_sum.upgraded_total,
            arch_sum.cycles_detected,
            if arch_sum.top_upgrade.is_empty() { "none" } else { arch_sum.top_upgrade.as_str() }
        );
        push_wrapped(&mut lines, "  * ", &health_msg);
        advances_count += 1;
    }
    if brains.exists || camp.total_discoveries > 0 {
        let stg = camp.stages.iter().find(|s| s.status != "DONE").or_else(|| camp.stages.last());
        let camp_str = stg
            .map(|s| format!("4-Day Creative Campaign Stage {} ({}, {} discoveries)", s.id, s.status, camp.total_discoveries))
            .unwrap_or_else(|| format!("{} campaign discoveries", camp.total_discoveries));
        let brain_msg = format!(
            "8-Brain Co-Evolution & Creative Discovery: {} gens at Elo {:.1} ({:.1} us O(1) inference, {:.0} train samples/sec); {}.",
            brains.gens, brains.elo, brains.infer_o1_us, brains.train_sps, camp_str
        );
        push_wrapped(&mut lines, "  * ", &brain_msg);
        advances_count += 1;
    }

    // Section 2: System Snapshot
    lines.push(String::new());
    lines.push("[2] ENGINE, GRAPHICS & SYSTEM SNAPSHOT".into());
    lines.push("----------------------------------------------------------------------------".into());
    if !kb.engine_line.is_empty() {
        let res = kb_kv(&kb.engine_line, "res");
        let t1 = kb_kv(&kb.engine_line, "1T");
        let t8 = kb_kv(&kb.engine_line, "8T");
        let sp = kb_kv(&kb.engine_line, "speedup");
        let mt = kb_kv(&kb.engine_line, "max_tile");
        let mavg = kb_kv(&kb.engine_line, "models_avg");
        push_wrapped(
            &mut lines,
            "  * ",
            &format!(
                "EcstaticaHF Engine ({}): 1-thread {} -> 8-thread {} ({} speedup), max tile {}, models avg {}.",
                res, t1, t8, sp, mt, mavg
            ),
        );
    }
    if !kb.hyperfocal_line.is_empty() {
        let pts = kb_kv(&kb.hyperfocal_line, "pts");
        let gain = kb_kv(&kb.hyperfocal_line, "best_gain");
        let ratio = kb_kv(&kb.hyperfocal_line, "best_ratio");
        let err = kb_kv(&kb.hyperfocal_line, "max_rt_err");
        push_wrapped(
            &mut lines,
            "  * ",
            &format!(
                "Hyper-Focal Quantization ({} pts): peak gain {}, ratio {}, max round-trip error {}.",
                pts, gain, ratio, err
            ),
        );
    }
    if !kb.fiber_line.is_empty() {
        let fmean = kb_kv(&kb.fiber_line, "mean");
        let fmax = kb_kv(&kb.fiber_line, "max");
        push_wrapped(
            &mut lines,
            "  * ",
            &format!(
                "Particulate Anisotropy Envelope: mean {} (peak {}).",
                fmean, fmax
            ),
        );
    }
    if !kb.sae_line.is_empty() {
        let sae_c = kb_kv(&kb.sae_line, "sae");
        let sai_c = kb_kv(&kb.sae_line, "sai");
        let avg_r = kb_kv(&kb.sae_line, "avg_ratio");
        let rans_c = kb_kv(&kb.sae_line, "rans");
        let slv = if !kb.solver_line.is_empty() {
            format!(" | Solvers: {}", kb.solver_line.replace('|', ", "))
        } else {
            String::new()
        };
        push_wrapped(
            &mut lines,
            "  * ",
            &format!(
                "SAE/SAI Library Health: .sae {} verified, .sai {} verified, avg ratio {}x (rANS {}).{}",
                sae_c, sai_c, avg_r, rans_c, slv
            ),
        );
    }

    // Section 3: Next Focus
    lines.push(String::new());
    lines.push("[3] NEXT WEEK'S PRIORITY FOCUS".into());
    lines.push("----------------------------------------------------------------------------".into());
    if kb.plan_lines.is_empty() {
        push_wrapped(
            &mut lines,
            "  * ",
            "Run `sc_top_runs_deep_calc --once` to refresh MSOP planner targets.",
        );
    } else {
        for p in kb.plan_lines.iter().take(3) {
            let rank = kb_kv(p, "rank");
            let sub = kb_kv(p, "sub");
            let roi = kb_kv(p, "roi");
            let gain = kb_kv(p, "gain");
            let oracle = kb_kv(p, "oracle");
            push_wrapped(
                &mut lines,
                &format!("  {}. [{} | ROI {}] ", rank, sub, roi),
                &format!("{} (Verify: {})", gain, oracle),
            );
        }
    }

    lines.push(String::new());
    lines.push("----------------------------------------------------------------------------".into());
    lines.push(format!(
        "META: epoch={}|week={}|cycle={}|advances={}|source={}",
        now_s, ae.week_gen, kb.cycle_id, advances_count, ALPHA_EVOLVE_FILE
    ));
    lines.push("NOTE: Single-message digest generated by sc_top_runs_deep_calc; each weekly".into());
    lines.push("      update atomically replaces the prior message for clean reading.".into());

    let content = lines.join("\r\n") + "\r\n";
    let ws_out = workspace.join(WEEKLY_UPDATE_FILE);
    write_atomic_str(&ws_out, &content)?;

    // Deliver atomically to the user's SAE library when explicitly overridden or when running
    // against a real workspace (never pollute the user's live sae_lib during temp-dir unit tests).
    let sae_lib_dir = match sae_lib_override {
        Some(dir) => Some(dir.to_path_buf()),
        None => {
            let is_real_ws = workspace.join("Cargo.toml").is_file()
                && workspace.join("src").join("lib.rs").is_file();
            if is_real_ws {
                let d = resolve_sae_lib_dir_for_digest();
                if d.is_dir() {
                    Some(d)
                } else {
                    None
                }
            } else {
                None
            }
        }
    };

    let mut sae_lib_path = String::new();
    if let Some(lib_dir) = sae_lib_dir {
        fs::create_dir_all(&lib_dir).map_err(|e| format!("weekly_digest_mkdir_err:{}", e))?;
        let dest = lib_dir.join(WEEKLY_UPDATE_FILE);
        write_atomic_str(&dest, &content)?;
        sae_lib_path = dest.to_string_lossy().into_owned();
    }

    Ok(WeeklyDigestSummary {
        exists: true,
        path: ws_out.to_string_lossy().into_owned(),
        sae_lib_path,
        week_gen: ae.week_gen,
        cycle_id: kb.cycle_id,
        generated_epoch: now_s,
        generated_utc: utf_stamp,
        headline,
        advances_count,
        bytes: content.len(),
    })
}

/// Regenerates the plain-text weekly update when missing, when the week rolls over,
/// when 7 days have elapsed, or when >= 1 hour elapsed since the last refresh.
pub fn maybe_update_weekly_digest(
    workspace: &Path,
    now_s: u64,
    force: bool,
) -> Result<Option<WeeklyDigestSummary>, String> {
    let ws_out = workspace.join(WEEKLY_UPDATE_FILE);
    let ae = load_or_seed_alpha_evolve(workspace);

    let need_regen = if force || !ws_out.is_file() {
        true
    } else if let Some(txt) = read_text_lossy(&ws_out) {
        let (prev_wk, _prev_cyc, prev_epoch, _, _, _) = parse_digest_header(&txt);
        let age = now_s.saturating_sub(prev_epoch);
        let is_real_ws = workspace.join("Cargo.toml").is_file()
            && workspace.join("src").join("lib.rs").is_file();
        let lib_missing = if is_real_ws {
            let d = resolve_sae_lib_dir_for_digest();
            d.is_dir() && !d.join(WEEKLY_UPDATE_FILE).is_file()
        } else {
            false
        };
        prev_wk != ae.week_gen
            || age >= WEEKLY_WINDOW_SECS
            || age >= 3_600
            || prev_epoch == 0
            || lib_missing
    } else {
        true
    };

    if need_regen {
        let rep = generate_weekly_digest(workspace, None, now_s)?;
        Ok(Some(rep))
    } else {
        Ok(None)
    }
}

pub fn read_weekly_digest_summary(workspace: &Path) -> WeeklyDigestSummary {
    let ws_out = workspace.join(WEEKLY_UPDATE_FILE);
    let lib_out = resolve_sae_lib_dir_for_digest().join(WEEKLY_UPDATE_FILE);
    let sae_lib_path = if lib_out.is_file() {
        lib_out.to_string_lossy().into_owned()
    } else {
        String::new()
    };
    let Some(txt) = read_text_lossy(&ws_out) else {
        return WeeklyDigestSummary {
            path: ws_out.to_string_lossy().into_owned(),
            sae_lib_path,
            ..WeeklyDigestSummary::default()
        };
    };
    let (week_gen, cycle_id, generated_epoch, generated_utc, headline, advances_count) =
        parse_digest_header(&txt);
    WeeklyDigestSummary {
        exists: true,
        path: ws_out.to_string_lossy().into_owned(),
        sae_lib_path,
        week_gen,
        cycle_id,
        generated_epoch,
        generated_utc,
        headline,
        advances_count,
        bytes: txt.len(),
    }
}

pub fn format_weekly_digest_compact(s: &WeeklyDigestSummary) -> String {
    if !s.exists {
        return "week=0|status=PENDING".to_string();
    }
    format!(
        "week={}|cycle={}|advances={}|bytes={}|utc={}",
        s.week_gen, s.cycle_id, s.advances_count, s.bytes, s.generated_utc
    )
}

/// Refreshes and returns the digest using the current wall-clock timestamp.
pub fn refresh_weekly_digest_now(
    workspace: &Path,
    sae_lib_override: Option<&Path>,
) -> Result<WeeklyDigestSummary, String> {
    generate_weekly_digest(workspace, sae_lib_override, now_secs())
}

//! Shared offline persistence, timestamp, math, and directory helpers for `deep_calc`
//! modules (`deep_arch_audit`, `deep_batch_pruner`, `deep_brains`, `deep_bug_hunt`,
//! `deep_neural_pipe`, `deep_neural_quests`, `deep_opt_missions`, `eccentricity_journal`).
//!
//! Pure `std` only — eliminates duplicated I/O, retry-rename, and sanitization boilerplate.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Deterministic SplitMix64 hash mixer shared across neural and LM subsystems.
#[inline(always)]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Current UNIX epoch timestamp in seconds (0 on clock failure).
#[inline]
pub fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Lossy UTF-8 file read returning `None` if the file cannot be read.
pub fn read_text_lossy(path: &Path) -> Option<String> {
    fs::read(path)
        .ok()
        .map(|b| String::from_utf8_lossy(&b).into_owned())
}

#[cfg(windows)]
fn move_file_replace_writethrough(src: &Path, dst: &Path) -> Result<(), String> {
    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileExW(
            lpExistingFileName: *const u16,
            lpNewFileName: *const u16,
            dwFlags: u32,
        ) -> i32;
    }
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    let to_w = |p: &Path| -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
    };
    let wsrc = to_w(src);
    let wdst = to_w(dst);
    let ok = unsafe {
        MoveFileExW(
            wsrc.as_ptr(),
            wdst.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if ok != 0 {
        Ok(())
    } else {
        Err(format!("{}", std::io::Error::last_os_error()))
    }
}

/// Windows-safe, power-loss-durable atomic byte write using `.tmp.<pid>` staging,
/// `sync_all()` flush, and `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)`.
pub fn write_atomic_bytes(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(par) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(par).map_err(|e| format!("mkdir_err:{}", e))?;
    }
    static IO_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = IO_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = PathBuf::from(format!("{}.tmp.{}.{}", path.display(), std::process::id(), seq));
    let write_res = (|| -> Result<(), String> {
        let mut f = fs::File::create(&tmp).map_err(|e| format!("tmp_create_err:{}", e))?;
        f.write_all(data)
            .map_err(|e| format!("tmp_write_err:{}", e))?;
        f.sync_all().map_err(|e| format!("tmp_sync_err:{}", e))
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    #[cfg(windows)]
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_file() {
            let mut perms = meta.permissions();
            if perms.readonly() {
                #[allow(clippy::permissions_set_readonly_false)]
                perms.set_readonly(false);
                let _ = fs::set_permissions(path, perms);
            }
        }
    }
    const BACKOFF_MS: [u64; 5] = [10, 25, 50, 100, 200];
    for attempt in 0..=BACKOFF_MS.len() {
        #[cfg(windows)]
        let res = move_file_replace_writethrough(&tmp, path);
        #[cfg(not(windows))]
        let res = fs::rename(&tmp, path).map_err(|e| format!("{}", e));
        match res {
            Ok(()) => return Ok(()),
            Err(_) if attempt < BACKOFF_MS.len() => {
                thread::sleep(Duration::from_millis(BACKOFF_MS[attempt]));
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                return Err(format!("rename_err:{}", e));
            }
        }
    }
    Ok(())
}

/// Backup path sibling `<path>.bak` used for power-loss recovery.
pub fn backup_sibling_path(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.bak", path.display()))
}

/// Durable write that first mirrors the existing non-empty good file to `<path>.bak`,
/// then atomically commits `data` via `write_atomic_bytes`.
pub fn write_durable_with_backup(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Ok(prev) = fs::read(path) {
        if !prev.is_empty() {
            let bak = backup_sibling_path(path);
            write_atomic_bytes(&bak, &prev)?;
        }
    }
    write_atomic_bytes(path, data)
}

/// Reads UTF-8 lossy text from `path`, falling back to `<path>.bak` if the primary
/// file is missing, unreadable, empty, or lacks `required_magic`.
pub fn read_text_with_backup(path: &Path, required_magic: &str) -> Option<(String, bool)> {
    let valid = |s: &str| !s.trim().is_empty() && (required_magic.is_empty() || s.contains(required_magic));
    if let Some(txt) = read_text_lossy(path) {
        if valid(&txt) {
            return Some((txt, false));
        }
    }
    let bak = backup_sibling_path(path);
    if let Some(txt) = read_text_lossy(&bak) {
        if valid(&txt) {
            return Some((txt, true));
        }
    }
    None
}

/// Atomic UTF-8 text write backed by `write_atomic_bytes`.
#[inline]
pub fn write_atomic_str(path: &Path, content: &str) -> Result<(), String> {
    write_atomic_bytes(path, content.as_bytes())
}

/// Sanitizes pipe/newline delimiters into `;` / spaces for ledger fields.
pub fn sanitize_field(s: &str) -> String {
    s.replace('|', ";")
        .replace(['\r', '\n'], " ")
        .trim()
        .to_string()
}

/// Sanitizes pipe/newline delimiters into `/` / spaces for path-friendly ledger fields.
pub fn sanitize_slash(s: &str) -> String {
    s.replace('|', "/")
        .replace(['\r', '\n'], " ")
        .trim()
        .to_string()
}

/// Numerically bounded logistic sigmoid `1 / (1 + e^-z)`.
#[inline]
pub fn sigmoid_f64(z: f64) -> f64 {
    if z >= 30.0 {
        1.0
    } else if z <= -30.0 {
        0.0
    } else {
        1.0 / (1.0 + (-z).exp())
    }
}

/// Collects direct files with matching extension inside `dir`, sorted deterministically.
pub fn collect_sorted_ext_files(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() || !ft.is_file() {
                continue;
            }
            let p = ent.path();
            if p.extension()
                .and_then(|s| s.to_str())
                .map(|e| e.eq_ignore_ascii_case(ext))
                .unwrap_or(false)
            {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Splits comma/newline top-level DSL tokens while preserving nested `(...)`.
pub fn split_top_level_commas(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for ch in raw.chars() {
        match ch {
            '(' | '[' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' if depth == 0 => {
                let t = cur.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
    out
}

pub const DEEP_CALC_PROGRESS_LOG_FILE: &str = "deep calc.txt";
pub const ROLLING_LEDGER_FILE: &str = "DEEP_CALC_ROLLING_LEDGER.txt";
const WRITE_TIME_PROGRESS_MAX_LINES: usize = 160;
const WRITE_TIME_PROGRESS_MAX_BYTES: usize = 40 * 1024;
const WRITE_TIME_PROGRESS_KEEP_TAIL: usize = 40;
const WRITE_TIME_ROLLING_MAX_LINES: usize = 45;

pub fn compute_workspace_fingerprint(ws: &std::path::Path) -> String {
    let mut seen = std::collections::HashSet::<PathBuf>::new();
    let mut count = 0usize;
    let mut total_bytes = 0u64;
    let mut newest_mod = 0u64;
    let mut record = |ep: PathBuf| {
        if !seen.insert(ep.clone()) {
            return;
        }
        count += 1;
        if let Ok(md) = std::fs::metadata(&ep) {
            total_bytes += md.len();
            if let Ok(mt) = md.modified() {
                if let Ok(dur) = mt.duration_since(std::time::UNIX_EPOCH) {
                    newest_mod = newest_mod.max(dur.as_secs());
                }
            }
        }
    };
    for ep in collect_rust_files(ws) {
        record(ep);
    }
    for dir in ["selfhost", "games", "examples", "stdlib"] {
        let p = ws.join(dir);
        if let Ok(rd) = std::fs::read_dir(p) {
            for ent in rd.flatten() {
                let ep = ent.path();
                if let Some(ext) = ep.extension().and_then(|s| s.to_str()) {
                    if matches!(ext, "rs" | "sc" | "sclib" | "sae") {
                        record(ep);
                    }
                }
            }
        }
    }
    format!("files={}_bytes={}_mt={}", count, total_bytes, newest_mod)
}

fn read_kb_cycle_and_health_io(workspace: &std::path::Path) -> (String, String) {
    let Ok(txt) = std::fs::read_to_string(workspace.join("DEEP_CALC_KB.txt")) else {
        return ("0".to_string(), "na".to_string());
    };
    let mut cycle = "0".to_string();
    let mut health = "na".to_string();
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("DCKB1|") {
            for p in rest.split('|') {
                if let Some(v) = p.strip_prefix("cycle=") {
                    cycle = v.to_string();
                }
            }
        } else if let Some(rest) = line.strip_prefix("MSOP|") {
            for p in rest.split('|') {
                if let Some(v) = p.strip_prefix("overall_health=") {
                    health = v.to_string();
                }
            }
        }
    }
    (cycle, health)
}

fn ensure_progress_log_header_io(workspace: &std::path::Path) -> Result<std::path::PathBuf, String> {
    let path = workspace.join(DEEP_CALC_PROGRESS_LOG_FILE);
    let needs_header = match std::fs::metadata(&path) {
        Ok(m) => m.len() == 0,
        Err(_) => true,
    };
    if needs_header {
        let header = concat!(
            "================================================================================\n",
            "sc_top_runs <-> sc_top_runs_deep_calc — LIVE PROGRESS LOG (`deep calc.txt`)\n",
            "Format: LOG|ts=<epoch>|src=<tool>|event=<kind>|kb_cycle=<N>|health=<H>|<detail>\n",
            "================================================================================\n"
        );
        std::fs::write(&path, header).map_err(|e| format!("write_progress_log_header:{}", e))?;
    }
    Ok(path)
}

fn parse_progress_burst(detail: &str) -> (&str, usize) {
    let trimmed = detail.trim_end();
    if let Some(pos) = trimmed.rfind(" [x") {
        let rest = &trimmed[pos + 3..];
        if let Some(num) = rest.strip_suffix(']') {
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(n) = num.parse::<usize>() {
                    return (&trimmed[..pos], n.max(1));
                }
            }
        }
    }
    (trimmed, 1)
}

fn split_log_record_sig(line: &str) -> Option<(&str, &str, &str, usize)> {
    if !line.starts_with("LOG|") {
        return None;
    }
    let mut parts = line.splitn(7, '|');
    let _p0 = parts.next()?;
    let _p1 = parts.next()?;
    let src = parts.next()?.strip_prefix("src=").unwrap_or("");
    let event = parts.next()?.strip_prefix("event=").unwrap_or("");
    let _p4 = parts.next()?;
    let _p5 = parts.next()?;
    let detail = parts.next()?;
    let (base, cnt) = parse_progress_burst(detail);
    Some((src, event, base, cnt))
}

fn is_high_signal_log_event_io(event: &str) -> bool {
    matches!(
        event,
        "MILESTONE"
            | "GOOD_RESULT"
            | "BUG_FIX"
            | "ARCH_UPGRADE"
            | "LOG_PRUNE"
            | "CREATIVE_DISCOVERY"
    )
}

/// Appends a single-line structured progress record to `deep calc.txt` with
/// consecutive `[xN]` burst coalescing and bounded write-time tail retention.
pub fn append_progress_log_entry(
    workspace: &std::path::Path,
    source: &str,
    event: &str,
    detail: &str,
) -> Result<usize, String> {
    let path = ensure_progress_log_header_io(workspace)?;
    let (cycle, health) = read_kb_cycle_and_health_io(workspace);
    let clean = |s: &str| -> String {
        s.replace(['\r', '\n'], " ").trim().to_string()
    };
    let clean_src = clean(source);
    let clean_ev = clean(event);
    let clean_det = clean(detail);
    let prefix = format!(
        "LOG|ts={}|src={}|event={}|kb_cycle={}|health={}",
        now_secs(),
        clean_src,
        clean_ev,
        cycle,
        health
    );
    let new_line = format!("{}|{}", prefix, clean_det);
    let existing = read_text_lossy(&path).unwrap_or_default();
    let (new_base, new_cnt) = parse_progress_burst(&clean_det);

    let mut collapsed_last = false;
    let mut header_lines: Vec<String> = Vec::new();
    let mut log_lines: Vec<String> = Vec::new();
    let mut seen_log = false;
    for l in existing.lines() {
        if !seen_log && !l.starts_with("LOG|") {
            header_lines.push(l.to_string());
        } else if !l.trim().is_empty() {
            seen_log = true;
            log_lines.push(l.to_string());
        }
    }

    if let Some(last) = log_lines.last_mut() {
        if let Some((lsrc, lev, lbase, lcnt)) = split_log_record_sig(last) {
            if lsrc == clean_src && lev == clean_ev && lbase == new_base {
                let total = lcnt.saturating_add(new_cnt);
                *last = format!("{}|{} [x{}]", prefix, new_base, total);
                collapsed_last = true;
            }
        }
    }

    if !collapsed_last {
        if log_lines.len() < WRITE_TIME_PROGRESS_MAX_LINES
            && existing.len() + new_line.len() + 1 <= WRITE_TIME_PROGRESS_MAX_BYTES
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .map_err(|e| format!("open_progress_log:{}", e))?;
            writeln!(f, "{}", new_line).map_err(|e| format!("append_progress_log:{}", e))?;
            return Ok(log_lines.len() + 1);
        }
        log_lines.push(new_line);
    }

    // Enforce write-time cap (retaining high-signal milestones and latest tail).
    let header_bytes: usize = header_lines.iter().map(|s| s.len() + 1).sum();
    let tail_keep = WRITE_TIME_PROGRESS_KEEP_TAIL.min(log_lines.len());
    let head_len = log_lines.len().saturating_sub(tail_keep);
    let mut keep = vec![true; log_lines.len()];
    let mut kept_cnt = log_lines.len();
    let mut est_bytes = header_bytes + log_lines.iter().map(|l| l.len() + 1).sum::<usize>();
    for idx in 0..head_len {
        if kept_cnt <= WRITE_TIME_PROGRESS_MAX_LINES && est_bytes <= WRITE_TIME_PROGRESS_MAX_BYTES {
            break;
        }
        let is_hi = split_log_record_sig(&log_lines[idx])
            .map(|(_, ev, _, _)| is_high_signal_log_event_io(ev))
            .unwrap_or(false);
        if !is_hi {
            keep[idx] = false;
            kept_cnt -= 1;
            est_bytes = est_bytes.saturating_sub(log_lines[idx].len() + 1);
        }
    }
    if kept_cnt > WRITE_TIME_PROGRESS_MAX_LINES || est_bytes > WRITE_TIME_PROGRESS_MAX_BYTES {
        let droppable_end = log_lines.len().saturating_sub(12usize.min(log_lines.len()));
        for idx in 0..droppable_end {
            if kept_cnt <= WRITE_TIME_PROGRESS_MAX_LINES && est_bytes <= WRITE_TIME_PROGRESS_MAX_BYTES {
                break;
            }
            if keep[idx] {
                keep[idx] = false;
                kept_cnt -= 1;
                est_bytes = est_bytes.saturating_sub(log_lines[idx].len() + 1);
            }
        }
    }

    let kept_logs: Vec<String> = log_lines
        .into_iter()
        .zip(keep.into_iter())
        .filter_map(|(l, k)| if k { Some(l) } else { None })
        .collect();
    let out_cnt = kept_logs.len();
    header_lines.extend(kept_logs);
    let rendered = header_lines.join("\n") + "\n";
    write_atomic_str(&path, &rendered)?;
    Ok(out_cnt)
}

/// Returns the last `max_lines` non-empty lines from `deep calc.txt`.
pub fn read_progress_log_tail(workspace: &std::path::Path, max_lines: usize) -> Vec<String> {
    let Ok(txt) = std::fs::read_to_string(workspace.join(DEEP_CALC_PROGRESS_LOG_FILE)) else {
        return Vec::new();
    };
    let lines: Vec<String> = txt
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty())
        .map(String::from)
        .collect();
    let keep = max_lines.clamp(1, 60);
    let start = lines.len().saturating_sub(keep);
    lines[start..].to_vec()
}

/// Appends an entry to `DEEP_CALC_ROLLING_LEDGER.txt`, bounding retained event
/// lines at write time so ledger files remain compact.
pub fn append_rolling_ledger(workspace: &std::path::Path, line: &str) {
    let lp = workspace.join(ROLLING_LEDGER_FILE);
    let existing = read_text_lossy(&lp).unwrap_or_else(|| {
        "================================================================================\n\
         sc_top_runs_deep_calc — CONTINUOUS ROLLING 3-WEEK OPT & 3-DAY CREATIVE LEDGER\n\
         ================================================================================\n"
            .to_string()
    });
    let mut headers: Vec<String> = Vec::new();
    let mut events: Vec<String> = Vec::new();
    let mut seen_event = false;
    for l in existing.lines() {
        if !seen_event
            && !l.starts_with("WAKEUP|")
            && !l.starts_with("ROLL")
            && !l.starts_with("WORK_")
        {
            headers.push(l.to_string());
        } else if !l.trim().is_empty() {
            seen_event = true;
            events.push(l.to_string());
        }
    }
    let clean = line.trim_end();
    if !clean.is_empty() {
        events.push(clean.to_string());
    }
    let start = events.len().saturating_sub(WRITE_TIME_ROLLING_MAX_LINES);
    headers.extend(events.into_iter().skip(start));
    let _ = write_atomic_str(&lp, &(headers.join("\n") + "\n"));
}

pub fn read_rolling_ledger_count(workspace: &std::path::Path) -> usize {
    let lp = workspace.join(ROLLING_LEDGER_FILE);
    let Some(txt) = read_text_lossy(&lp) else {
        return 0;
    };
    txt.lines()
        .filter(|l| {
            l.starts_with("ROLL3W|")
                || l.starts_with("ROLL3D|")
                || l.starts_with("WAKEUP|")
                || l.starts_with("ROLLWORK|")
                || l.starts_with("ROLLWORK_ALL|")
                || l.starts_with("WORK_UPDATE|")
        })
        .count()
}

/// Reads `DEEP_CALC_NEURAL_PIPE_QUEUE.txt` (`T|...` rows) directly from disk without
/// creating a module dependency on `deep_neural_pipe`.
pub fn pick_pipe_mission_boost_from_disk(
    workspace: &std::path::Path,
    eligible_mission_ids: &[String],
) -> Option<(String, String, f64)> {
    let txt = read_text_lossy(&workspace.join("DEEP_CALC_NEURAL_PIPE_QUEUE.txt"))?;
    let eligible: std::collections::HashSet<&str> =
        eligible_mission_ids.iter().map(String::as_str).collect();
    let mut best: Option<(u8, f64, String, String)> = None;

    for line in txt.lines() {
        let Some(rest) = line.trim().strip_prefix("T|") else {
            continue;
        };
        let p: Vec<&str> = rest.split('|').collect();
        if p.len() < 12 {
            continue;
        }
        let tid = p[0];
        let mid = p[3];
        let status = p[5];
        let p_admit: f64 = p[10].parse().unwrap_or(0.5);
        let verdict = p[11];
        if status == "DONE" {
            continue;
        }
        if status != "PROMOTED" && verdict != "ADMIT" {
            continue;
        }
        if mid.is_empty() || !eligible.contains(mid) {
            continue;
        }
        let prio = if status == "PROMOTED" { 0u8 } else { 1u8 };
        let replace = match &best {
            None => true,
            Some((bp, bs, _, _)) => prio < *bp || (prio == *bp && p_admit > *bs),
        };
        if replace {
            best = Some((prio, p_admit, tid.to_string(), mid.to_string()));
        }
    }
    best.map(|(_, score, tid, mid)| (tid, mid, score))
}

/// Appends a pending neural-pipe dispatch outcome into `DEEP_CALC_PIPE_OUTCOMES.tmp`
/// to break `deep_opt_missions <-> deep_neural_pipe` coupling cleanly.
pub fn append_pipe_dispatch_outcome_pending(
    workspace: &std::path::Path,
    task_id: &str,
    yielded_good: bool,
    note: &str,
) {
    use std::io::Write;
    let p = workspace.join("DEEP_CALC_PIPE_OUTCOMES.tmp");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
        let _ = writeln!(
            f,
            "OUTCOME|{}|{}|{}",
            sanitize_field(task_id),
            if yielded_good { 1 } else { 0 },
            sanitize_field(note)
        );
    }
}

/// Shared online logistic dot-product + sigmoid helper used by `deep_neural_pipe` and `deep_neural_quests`.
#[inline]
pub fn dot_sigmoid(weights: &[f64], bias: f64, feats: &[f64]) -> f64 {
    let mut z = bias;
    for (&w, &x) in weights.iter().zip(feats.iter()) {
        z += w * x;
    }
    sigmoid_f64(z)
}

pub const CODEBASE_GUIDE_FILE: &str = "DEEP_CALC_CODEBASE_GUIDE.txt";
pub const SOTA_RESEARCH_LOG_FILE: &str = "DEEP_CALC_SOTA_RESEARCH_LOG.txt";
pub const WEEKLY_UPDATE_FILE: &str = "DEEP_CALC_WEEKLY_UPDATE.txt";

/// Standard 64-bit FNV-1a hash shared by DOS fingerprinting, corpus shingling, and checkpoint checks.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3_u64);
    }
    h
}

/// Collects sorted `.rs` files under `root/src`, `root/src/bin`, and `root/crates/*/src{,/bin}`.
pub fn collect_rust_files(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = collect_sorted_ext_files(&root.join("src"), "rs");
    out.extend(collect_sorted_ext_files(&root.join("src/bin"), "rs"));
    let crates_dir = root.join("crates");
    if let Ok(rd) = std::fs::read_dir(&crates_dir) {
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_symlink() || !ft.is_dir() {
                continue;
            }
            let p = ent.path();
            out.extend(collect_sorted_ext_files(&p.join("src"), "rs"));
            out.extend(collect_sorted_ext_files(&p.join("src/bin"), "rs"));
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Formats UNIX seconds into `YYYY-MM-DD HH:MM UTC` via civil calendar conversion (zero external crates).
pub fn format_utc_datetime(epoch_secs: u64) -> String {
    let days = (epoch_secs / 86_400) as i64;
    let rem = epoch_secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02} UTC",
        year, month, day, hour, min
    )
}

/// Resolves the active user SAE library folder from `sae_updater_config.txt` if present,
/// falling back to `%USERPROFILE%\sae_lib`.
pub fn resolve_sae_lib_dir_for_digest() -> PathBuf {
    if let Ok(la) = std::env::var("LOCALAPPDATA") {
        let cfg_p = PathBuf::from(la)
            .join("Programs")
            .join("SAE_Runner")
            .join("sae_updater_config.txt");
        if let Some(txt) = read_text_lossy(&cfg_p) {
            for line in txt.lines() {
                let tr = line.trim();
                if let Some((k, v)) = tr.split_once('=') {
                    if k.trim().eq_ignore_ascii_case("sae_lib_dir") && !v.trim().is_empty() {
                        return PathBuf::from(v.trim());
                    }
                }
            }
        }
    }
    if let Ok(up) = std::env::var("USERPROFILE") {
        if !up.trim().is_empty() {
            return PathBuf::from(up.trim()).join("sae_lib");
        }
    }
    PathBuf::from("sae_lib")
}

/// Null-terminated UTF-16 copy helper for fixed-size Win32 tray notification buffers.
pub fn fill_wide_buf(dst: &mut [u16], s: &str) {
    for u in dst.iter_mut() {
        *u = 0;
    }
    if dst.is_empty() {
        return;
    }
    let cap = dst.len() - 1;
    let mut n = 0usize;
    for ch in s.encode_utf16() {
        if n >= cap {
            break;
        }
        // Never leave a lone UTF-16 high surrogate at the truncation boundary.
        if (0xD800..=0xDBFF).contains(&ch) && n + 1 >= cap {
            break;
        }
        dst[n] = ch;
        n += 1;
    }
    dst[n] = 0;
}

#[cfg(windows)]
pub const WIN_CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
pub const WIN_BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;

/// Configures a child `Command` so it never creates or flashes a visible console window
/// on Windows, and optionally lowers process priority for unobtrusive background work.
pub fn configure_hidden_command(cmd: &mut std::process::Command, below_normal_priority: bool) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut flags = WIN_CREATE_NO_WINDOW;
        if below_normal_priority {
            flags |= WIN_BELOW_NORMAL_PRIORITY_CLASS;
        }
        cmd.creation_flags(flags);
    }
    #[cfg(not(windows))]
    {
        let _ = (cmd, below_normal_priority);
    }
}

#[cfg(windows)]
pub const WIN_DETACHED_PROCESS: u32 = 0x0000_0008;
#[cfg(windows)]
pub const WIN_CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
#[cfg(windows)]
pub const WIN_CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;

/// Configures a long-lived background daemon `Command` so stdin/stdout/stderr are detached
/// and it owns a fresh detached console-free process group on Windows.
pub fn configure_detached_daemon_command(cmd: &mut std::process::Command) {
    use std::process::Stdio;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(WIN_DETACHED_PROCESS | WIN_CREATE_NEW_PROCESS_GROUP | WIN_CREATE_NO_WINDOW);
    }
}

pub const COMPRESSED_BIN_MAGIC: &[u8; 8] = b"SCCZ1\0\0\0";

/// Compresses a binary payload with SLZ1 + rANS (`SCCZ1`) when smaller, and writes atomically.
pub fn write_compressed_bin(path: &Path, raw: &[u8]) -> Result<(), String> {
    if raw.len() > u32::MAX as usize {
        return Err(format!("raw_len_exceeds_u32:{}", raw.len()));
    }
    let slz = crate::sae::sc_sae_rt::lzss_compress(raw);
    let comp = crate::sae::sc_sae_rt::rans_compress(&slz);
    if comp.len() + 12 < raw.len() || raw.starts_with(COMPRESSED_BIN_MAGIC) {
        let mut out = Vec::with_capacity(12 + comp.len());
        out.extend_from_slice(COMPRESSED_BIN_MAGIC);
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&comp);
        write_atomic_bytes(path, &out)
    } else {
        write_atomic_bytes(path, raw)
    }
}

/// Reads either an `SCCZ1`-compressed binary checkpoint or a legacy uncompressed binary file.
pub fn read_compressed_bin(path: &Path, max_raw_bytes: usize) -> Result<Vec<u8>, String> {
    let raw = fs::read(path).map_err(|e| format!("bin_read_err:{}", e))?;
    if raw.len() >= 12 && &raw[..8] == COMPRESSED_BIN_MAGIC {
        let expected_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        if expected_len > max_raw_bytes {
            return Err(format!("compressed_len_exceeded:{}", expected_len));
        }
        let slz_cap = max_raw_bytes.saturating_add(max_raw_bytes / 8 + 64);
        let slz = crate::sae::sc_sae_rt::rans_decompress(&raw[12..], slz_cap)?;
        let out = crate::sae::sc_sae_rt::lzss_decompress(&slz, max_raw_bytes)?;
        if out.len() != expected_len {
            return Err(format!("compressed_len_mismatch:{}:{}", out.len(), expected_len));
        }
        return Ok(out);
    }
    if raw.len() > max_raw_bytes {
        return Err(format!("raw_len_exceeded:{}", raw.len()));
    }
    Ok(raw)
}

/// Encodes an `f32` slice using block-scaled symmetric `i8` quantization (4x smaller than raw `f32`).
pub fn push_quantized_f32_i8(out: &mut Vec<u8>, vals: &[f32]) {
    let mut max_abs = 0.0_f32;
    for &v in vals {
        let av = v.abs();
        if av.is_finite() && av > max_abs {
            max_abs = av;
        }
    }
    let scale = if max_abs > 1e-8 { max_abs / 127.0 } else { 1.0 };
    out.extend_from_slice(&scale.to_le_bytes());
    let inv_scale = 1.0 / scale;
    for &v in vals {
        let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
        out.push(q as u8);
    }
}

/// Decodes a block-scaled symmetric `i8` vector back into `dst`.
pub fn read_quantized_f32_i8(raw: &[u8], off: &mut usize, dst: &mut [f32]) -> bool {
    let Some(sc_end) = off.checked_add(4) else {
        return false;
    };
    let Some(sc_bytes) = raw.get(*off..sc_end) else {
        return false;
    };
    let scale = f32::from_le_bytes([sc_bytes[0], sc_bytes[1], sc_bytes[2], sc_bytes[3]]);
    if !scale.is_finite() {
        return false;
    }
    let Some(q_end) = sc_end.checked_add(dst.len()) else {
        return false;
    };
    let Some(q_bytes) = raw.get(sc_end..q_end) else {
        return false;
    };
    *off = q_end;
    for (d, &qb) in dst.iter_mut().zip(q_bytes.iter()) {
        *d = (qb as i8 as f32) * scale;
    }
    true
}

/// Reads either an `i8`-quantized vector (`quantized == true`) or raw `f32` LE floats into `dst`.
pub fn read_f32_slice_compat(raw: &[u8], off: &mut usize, dst: &mut [f32], quantized: bool) -> bool {
    if quantized {
        return read_quantized_f32_i8(raw, off, dst);
    }
    let Some(need) = dst.len().checked_mul(4) else {
        return false;
    };
    let Some(end) = off.checked_add(need) else {
        return false;
    };
    let Some(bytes) = raw.get(*off..end) else {
        return false;
    };
    *off = end;
    for (d, ch) in dst.iter_mut().zip(bytes.chunks_exact(4)) {
        *d = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
    }
    true
}

/// Pure-Rust IEEE-754 binary32 -> binary16 bit encoder (round-to-nearest).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return if mant == 0 { sign | 0x7C00 } else { sign | 0x7E00 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let round = 1u32 << (shift - 1);
        return sign | (((m + round) >> shift) as u16);
    }
    let rounded_mant = (mant + 0x0000_1000) >> 13;
    if rounded_mant >= 0x0400 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded_mant as u16)
}

/// Pure-Rust ASCII hex digit decoder (`0-9`, `a-f`, `A-F` -> `0..=15`).
#[inline]
pub fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Reads a `u16` little-endian length-prefixed UTF-8 (lossy) string bounded by `limit`.
pub fn read_u16_len_str(raw: &[u8], off: &mut usize, limit: usize) -> Option<String> {
    let bound = limit.min(raw.len());
    let len_end = off.checked_add(2)?;
    if len_end > bound {
        return None;
    }
    let n = u16::from_le_bytes([raw[*off], raw[*off + 1]]) as usize;
    let str_end = len_end.checked_add(n)?;
    if str_end > bound {
        return None;
    }
    *off = str_end;
    Some(String::from_utf8_lossy(&raw[len_end..str_end]).into_owned())
}

/// Pure-Rust JSON string field extractor (supports `\"`, `\\`, `\/`, `\n`, `\r`, `\t`, and `\uHHHH`).
pub fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let bytes = json.as_bytes();
    let mut pos = 0usize;
    while let Some(found) = json[pos..].find(&pat) {
        let after_key = pos + found + pat.len();
        let mut idx = after_key;
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() || bytes[idx] != b':' {
            pos = after_key;
            continue;
        }
        idx += 1;
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() || bytes[idx] != b'"' {
            pos = after_key;
            continue;
        }
        idx += 1;
        let mut out = String::new();
        let mut chars = json[idx..].chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                let Some(esc) = chars.next() else {
                    return None;
                };
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let read_h4 = |it: &mut std::str::Chars<'_>| -> Option<u32> {
                            let mut val = 0u32;
                            for _ in 0..4 {
                                let d = it.next()?;
                                val = (val << 4) | d.to_digit(16)?;
                            }
                            Some(val)
                        };
                        if let Some(code) = read_h4(&mut chars) {
                            if (0xD800..=0xDBFF).contains(&code) {
                                // UTF-16 surrogate pair: expect \uDC00..\uDFFF
                                let mut peek = chars.clone();
                                if peek.next() == Some('\\') && peek.next() == Some('u') {
                                    if let Some(low) = read_h4(&mut peek) {
                                        if (0xDC00..=0xDFFF).contains(&low) {
                                            chars = peek;
                                            let cp = 0x10000
                                                + ((code - 0xD800) << 10)
                                                + (low - 0xDC00);
                                            if let Some(decoded) = char::from_u32(cp) {
                                                out.push(decoded);
                                            }
                                        }
                                    }
                                }
                            } else if let Some(decoded) = char::from_u32(code) {
                                out.push(decoded);
                            }
                        }
                    }
                    other => out.push(other),
                }
                continue;
            }
            if ch == '"' {
                return Some(out);
            }
            out.push(ch);
        }
        return None;
    }
    None
}

/// If `bytes[i..]` starts a Rust raw string literal (`r"..."`, `r#"..."#`, `br#"..."#`),
/// returns `Some((hash_count, body_start_index))`.
pub fn rust_raw_str_prefix(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    if bytes[i] != b'r' {
        return None;
    }
    let valid_start = if i == 0 || !is_ident(bytes[i - 1]) {
        true
    } else {
        bytes[i - 1] == b'b' && (i == 1 || !is_ident(bytes[i - 2]))
    };
    if !valid_start {
        return None;
    }
    let mut j = i + 1;
    while j < bytes.len() && bytes[j] == b'#' {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'"' {
        Some((j - (i + 1), j + 1))
    } else {
        None
    }
}

/// Clears the read-only attribute on `path` if set (refuses symlinks); returns `true` when it was cleared.
pub fn clear_readonly_if_needed(path: &Path) -> bool {
    let Ok(md) = fs::symlink_metadata(path) else { return false };
    if md.file_type().is_symlink() {
        return false;
    }
    let mut perms = md.permissions();
    if perms.readonly() {
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        return fs::set_permissions(path, perms).is_ok();
    }
    false
}

/// Parses a single RFC-4180 CSV line (handling quoted commas and `""` escapes).
pub fn parse_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' {
            in_quotes = true;
        } else if c == ',' {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    out.push(cur);
    out
}

/// Escapes a CSV field according to RFC 4180.
pub fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Escapes a UTF-8 string as a JSON string body (without surrounding quotes).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_f16_bits_ieee_vectors() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f32_to_f16_bits(f32::NAN) & 0x7C00, 0x7C00);
        assert_ne!(f32_to_f16_bits(f32::NAN) & 0x03FF, 0);
        // Smallest positive normal f16 = 2^-14 = 6.1035156e-5
        assert_eq!(f32_to_f16_bits(6.1035156e-5), 0x0400);
        // Smallest positive subnormal f16 = 2^-24 = 5.9604645e-8
        assert_eq!(f32_to_f16_bits(5.9604645e-8), 0x0001);
        // Overflow rounds to +Inf
        assert_eq!(f32_to_f16_bits(100_000.0), 0x7C00);
        // Underflow flushes to +0
        assert_eq!(f32_to_f16_bits(1e-10), 0x0000);
    }

    #[test]
    fn workspace_fingerprint_tracks_crates_dir() {
        let base = std::env::temp_dir().join(format!("stackc_fp_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let crate_src = base.join("crates").join("demo").join("src");
        fs::create_dir_all(&crate_src).expect("mkdir");
        fs::create_dir_all(base.join("src")).expect("mkdir src");
        let f1 = base.join("src").join("lib.rs");
        fs::write(&f1, "pub fn a() {}\n").expect("write lib");
        let fp1 = compute_workspace_fingerprint(&base);
        let f2 = crate_src.join("mod_a.rs");
        fs::write(&f2, "pub fn b() -> i32 { 42 }\n").expect("write crate mod");
        let fp2 = compute_workspace_fingerprint(&base);
        let _ = fs::remove_dir_all(&base);
        assert_ne!(fp1, fp2, "fingerprint must detect changes under crates/*/src");
    }

    #[test]
    fn json_hex_and_len_str_helpers() {
        let j = r#"{"title": "hi \"world\"\nline2 \u0041\t\r", "other": 123}"#;
        assert_eq!(
            extract_json_string_field(j, "title").as_deref(),
            Some("hi \"world\"\nline2 A\t\r")
        );
        assert_eq!(extract_json_string_field(j, "other"), None);
        assert_eq!(hex_nibble(b'0'), Some(0));
        assert_eq!(hex_nibble(b'a'), Some(10));
        assert_eq!(hex_nibble(b'F'), Some(15));
        assert_eq!(hex_nibble(b'g'), None);
        let mut buf = Vec::new();
        buf.extend_from_slice(&5u16.to_le_bytes());
        buf.extend_from_slice(b"stack");
        let mut off = 0usize;
        assert_eq!(read_u16_len_str(&buf, &mut off, buf.len()).as_deref(), Some("stack"));
        assert_eq!(off, 7);
        assert_eq!(read_u16_len_str(&buf, &mut off, buf.len()), None);
    }

    #[test]
    fn json_utf8_surrogate_and_no_off_mutation_on_err() {
        let j = r#"{"msg": "Caf\u00e9 \uD83D\uDE00 ok", "b": "x\by\fz"}"#;
        assert_eq!(extract_json_string_field(j, "msg").as_deref(), Some("Café 😀 ok"));
        assert_eq!(extract_json_string_field(j, "b").as_deref(), Some("x\x08y\x0cz"));

        // Truncated u16 length-prefixed string must not mutate offset.
        let mut bad_str = Vec::new();
        bad_str.extend_from_slice(&10u16.to_le_bytes());
        bad_str.extend_from_slice(b"abc");
        let mut off = 0usize;
        assert_eq!(read_u16_len_str(&bad_str, &mut off, bad_str.len()), None);
        assert_eq!(off, 0);

        // NaN scale in quantized f32 must return false without mutating offset.
        let mut bad_q = Vec::new();
        bad_q.extend_from_slice(&f32::NAN.to_le_bytes());
        bad_q.extend_from_slice(&[1, 2, 3, 4]);
        let mut qdst = [0.0f32; 4];
        let mut qoff = 0usize;
        assert!(!read_quantized_f32_i8(&bad_q, &mut qoff, &mut qdst));
        assert_eq!(qoff, 0);
    }
}

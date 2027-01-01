//! RustBoost v2.2.0 — Stages 2 & 4 Engine:
//! - Stage 2 (`opt-rs`): Parallel Rust-source E-Graph superoptimizer + `FastModU32` detector.
//! - Stage 4A (`prewarm`): Parallel `QD=6` Win32 `PrefetchVirtualMemory` Standby RAM pre-warmer.
//! - Stage 4B (`measure`): Fair pre-compiled `.rlib` A/B link-time benchmark + `llvm-objdump` counter.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! Module `fan_out = 4`: `crate::deep_egraph`, `crate::deep_egraph_opt`, `crate::deep_hw`,
//! `crate::rust_boost_core`.

use std::cmp::Reverse;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::deep_egraph::{eg_parse_expr, egraph_saturate_and_extract, EgCostModel};
use crate::deep_egraph_opt::eg_verify_certified;
use crate::deep_hw::prefetch_file_standby_win32;
use crate::rust_boost_core::{
    active_rustc_bin, base_gc_flags_for_host, exe_name, json_escape, lld_flavor_for_host,
    probe_rust_boost_host, resolve_active_rust_lld, RUST_BOOST_VERSION,
};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

// ============================================================================
// Stage 2: Rust-Source E-Graph Superoptimizer (`opt-rs`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct RustOptHit {
    pub line: usize,
    pub orig_expr: String,
    pub opt_expr: String,
    pub cost_before: u32,
    pub cost_after: u32,
    pub saved_pct: f32,
    pub cert_method: String,
}

#[derive(Clone, Debug)]
pub struct FastModCandidate {
    pub line: usize,
    pub divisor: u32,
    pub snippet: String,
}

#[derive(Clone, Debug, Default)]
pub struct RustSourceOptReport {
    pub path: String,
    pub cost_model: String,
    pub lines_scanned: usize,
    pub candidates_checked: usize,
    pub hits: Vec<RustOptHit>,
    pub fastmod_candidates: Vec<FastModCandidate>,
}

pub fn strip_c_like_comments_and_strings(src: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut block_depth = 0usize;
    let mut raw_hashes: Option<usize> = None;
    let mut in_str = false;
    for (idx, line) in src.lines().enumerate() {
        let bytes = line.as_bytes();
        let mut clean = String::with_capacity(line.len());
        let mut i = 0usize;
        while i < bytes.len() {
            if let Some(nh) = raw_hashes {
                if bytes[i] == b'"' {
                    let mut matched = true;
                    for k in 0..nh {
                        if bytes.get(i + 1 + k).copied() != Some(b'#') {
                            matched = false;
                            break;
                        }
                    }
                    if matched {
                        raw_hashes = None;
                        i += 1 + nh;
                        continue;
                    }
                }
                i += 1;
                continue;
            }
            if block_depth > 0 {
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    block_depth += 1;
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    block_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if in_str {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                break;
            }
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth = 1;
                i += 2;
                continue;
            }
            // Detect Rust raw strings: r"...", r#"..."#, br"...", cr"...", cr#"..."#
            let prev_is_ident =
                i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let is_raw_prefix = bytes[i] == b'r'
                && (!prev_is_ident
                    || (i > 0
                        && matches!(bytes[i - 1], b'b' | b'c')
                        && (i == 1
                            || !(bytes[i - 2].is_ascii_alphanumeric() || bytes[i - 2] == b'_'))));
            if is_raw_prefix {
                let mut j = i + 1;
                let mut nh = 0usize;
                while j < bytes.len() && bytes[j] == b'#' {
                    nh += 1;
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    raw_hashes = Some(nh);
                    i = j + 1;
                    continue;
                }
            }
            if bytes[i] == b'"' {
                in_str = true;
                i += 1;
                continue;
            }
            if bytes[i] == b'\'' {
                // Skip simple char literals like 'a' or '\n' without touching lifetimes.
                if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                    i += 3;
                    continue;
                }
                if i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'' {
                    i += 4;
                    continue;
                }
            }
            if bytes[i] >= 0x80 {
                if let Some(ch) = line[i..].chars().next() {
                    clean.push(ch);
                    i += ch.len_utf8();
                    continue;
                }
            }
            clean.push(bytes[i] as char);
            i += 1;
        }
        let t = clean.trim();
        if !t.is_empty() && !t.starts_with("#[") && !t.starts_with("#![") {
            out.push((idx + 1, t.to_string()));
        }
    }
    out
}

fn has_arith_or_bit_op(s: &str) -> bool {
    s.contains('+')
        || s.contains('-')
        || s.contains('*')
        || s.contains('/')
        || s.contains('&')
        || s.contains('|')
        || s.contains('^')
        || s.contains("<<")
        || s.contains(">>")
}

pub fn normalize_expr_for_egraph(raw: &str) -> String {
    let mut s = raw.trim().trim_end_matches(';').trim().to_string();
    // Rewrite simple `ident.sqrt()`, `ident.abs()`, `ident.asinh()` to functional form.
    for method in ["sqrt", "abs", "asinh", "sinh", "cosh"] {
        let pat = format!(".{method}()");
        while let Some(pos) = s.find(&pat) {
            let before = &s[..pos];
            let start = before
                .char_indices()
                .rev()
                .find(|&(_, c)| !(c.is_ascii_alphanumeric() || c == '_'))
                .map(|(p, c)| p + c.len_utf8())
                .unwrap_or(0);
            let ident = &before[start..];
            if ident.is_empty() {
                break;
            }
            let repl = format!("{method}({ident})");
            let mut next = String::with_capacity(s.len() + 2);
            next.push_str(&s[..start]);
            next.push_str(&repl);
            next.push_str(&s[pos + pat.len()..]);
            s = next;
        }
    }
    // Strip numeric type suffixes from bare literals (e.g., `1u64` -> `1`, `1.0_f32` -> `1.0`).
    let suffixes = [
        "usize", "isize", "u128", "i128", "u64", "i64", "u32", "i32", "u16", "i16", "u8", "i8",
        "f64", "f32",
    ];
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let prev_is_ident = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
        if !prev_is_ident && bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_digit() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                if bytes[i] == b'.' && bytes.get(i + 1).copied() == Some(b'.') {
                    break;
                }
                i += 1;
            }
            let digits: String = s[start..i].chars().filter(|&c| c != '_').collect();
            out.push_str(&digits);
            let rest = &s[i..];
            for suf in suffixes {
                if let Some(after) = rest.strip_prefix(suf) {
                    let ok_boundary = after
                        .as_bytes()
                        .first()
                        .map(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
                        .unwrap_or(true);
                    if ok_boundary {
                        i += suf.len();
                        break;
                    }
                }
            }
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

pub fn find_fastmod_candidates(line_no: usize, line: &str) -> Vec<FastModCandidate> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let next = bytes.get(i + 1).copied();
            if next == Some(b'=') || next == Some(b'%') {
                i += 2;
                continue;
            }
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let start = j;
            while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b'_') {
                j += 1;
            }
            if j > start {
                // Skip float remainders, hex/bin/oct prefixes, and attached non-u32 suffixes.
                let after = bytes.get(j).copied();
                let is_radix = j == start + 1
                    && bytes[start] == b'0'
                    && matches!(after, Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O'));
                let is_float = matches!(after, Some(b'.' | b'e' | b'E'));
                let mut k = j;
                while k < bytes.len() && (bytes[k].is_ascii_alphanumeric() || bytes[k] == b'_') {
                    k += 1;
                }
                let suf = &line[j..k];
                let suf_ok = suf.is_empty() || matches!(suf, "u8" | "u16" | "u32" | "usize");
                if !is_radix && !is_float && suf_ok {
                    let digits: String = line[start..j].chars().filter(|&c| c != '_').collect();
                    if let Ok(d) = digits.parse::<u32>() {
                        if d >= 3 && !d.is_power_of_two() {
                            out.push(FastModCandidate {
                                line: line_no,
                                divisor: d,
                                snippet: line.chars().take(96).collect(),
                            });
                        }
                    }
                }
                i = k;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn extract_candidate_expr(line: &str) -> Option<&str> {
    let t = line.trim();
    if t.starts_with("use ")
        || t.starts_with("pub use ")
        || t.starts_with("pub(")
        || t.starts_with("fn ")
        || t.starts_with("pub fn ")
        || t.starts_with("async ")
        || t.starts_with("unsafe ")
        || t.starts_with("const ")
        || t.starts_with("pub const ")
        || t.starts_with("extern ")
        || t.starts_with("static ")
        || t.starts_with("pub static ")
        || t.starts_with("struct ")
        || t.starts_with("pub struct ")
        || t.starts_with("enum ")
        || t.starts_with("pub enum ")
        || t.starts_with("impl ")
        || t.starts_with("trait ")
        || t.starts_with("mod ")
        || t.starts_with("type ")
        || t.starts_with("pub type ")
        || t.starts_with("where ")
        || t.starts_with("for ")
        || t.starts_with("while ")
        || t.starts_with("if ")
        || t.starts_with("else if ")
        || t.starts_with("match ")
        || t.contains("==")
        || t.contains("!=")
        || t.contains("&&")
        || t.contains("||")
        || t.contains("->")
        || t.contains("=>")
        || t.contains("::")
        || t.contains("+=")
        || t.contains("-=")
        || t.contains("*=")
        || t.contains("/=")
        || t.contains("%=")
        || t.contains("&=")
        || t.contains("|=")
        || t.contains("^=")
        || t.contains("<<=")
        || t.contains(">>=")
    {
        return None;
    }
    let rhs = if let Some(rest) = t.strip_prefix("return ") {
        rest
    } else if let Some(eq_pos) = t.find('=') {
        let prev = eq_pos.checked_sub(1).and_then(|p| t.as_bytes().get(p)).copied();
        let next = t.as_bytes().get(eq_pos + 1).copied();
        if matches!(prev, Some(b'<') | Some(b'>') | Some(b'=') | Some(b'!'))
            || matches!(next, Some(b'='))
        {
            return None;
        }
        &t[eq_pos + 1..]
    } else {
        t
    };
    let expr = rhs.trim().trim_end_matches(';').trim();
    if expr.len() < 5 || expr.len() > 140 || expr.contains('{') || expr.contains('}') {
        return None;
    }
    if !has_arith_or_bit_op(expr) {
        return None;
    }
    Some(expr)
}

/// Scans a real `.rs` source file for E-Graph-certifiable simplifications and `FastModU32` candidates.
pub fn opt_rust_source_file(path: &Path, cost_mode: &str) -> Result<RustSourceOptReport, String> {
    let src = fs::read_to_string(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let model = match cost_mode.to_ascii_lowercase().as_str() {
        "latency" | "lat" => EgCostModel::Latency,
        "size" | "codesize" => EgCostModel::CodeSize,
        _ => EgCostModel::Fma,
    };

    let cleaned = strip_c_like_comments_and_strings(&src);
    let mut rep = RustSourceOptReport {
        path: path.to_string_lossy().to_string(),
        cost_model: model.eg_model_name().to_string(),
        lines_scanned: src.lines().count(),
        ..Default::default()
    };

    for (line_no, line) in &cleaned {
        rep.fastmod_candidates
            .extend(find_fastmod_candidates(*line_no, line));

        let Some(raw_expr) = extract_candidate_expr(line) else {
            continue;
        };
        let norm = normalize_expr_for_egraph(raw_expr);
        let Ok(orig_ast) = eg_parse_expr(&norm) else {
            continue;
        };
        rep.candidates_checked += 1;
        let Ok(eg) = egraph_saturate_and_extract(&norm, model, 8) else {
            continue;
        };
        if eg.cost_after >= eg.cost_before || eg.opt_expr == eg.orig_expr {
            continue;
        }
        let Ok(opt_ast) = eg_parse_expr(&eg.opt_expr) else {
            continue;
        };
        let (cert_method, cert_ok) = eg_verify_certified(&orig_ast, &opt_ast);
        if cert_ok {
            rep.hits.push(RustOptHit {
                line: *line_no,
                orig_expr: eg.orig_expr,
                opt_expr: eg.opt_expr,
                cost_before: eg.cost_before,
                cost_after: eg.cost_after,
                saved_pct: eg.saved_pct,
                cert_method: cert_method.to_string(),
            });
        }
    }
    Ok(rep)
}

fn collect_rs_files_recursive(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 32 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let Ok(ft) = ent.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let p = ent.path();
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if ft.is_dir() {
            if matches!(
                name.as_str(),
                "target" | ".git" | "node_modules" | ".cargo" | ".venv" | "vendor"
            ) {
                continue;
            }
            collect_rs_files_recursive(&p, depth + 1, out);
        } else if ft.is_file()
            && p.extension()
                .map(|e| e.eq_ignore_ascii_case("rs"))
                .unwrap_or(false)
        {
            out.push(p);
        }
    }
}

/// Scans a single `.rs` file or recursively scans all `.rs` files in a directory in parallel.
pub fn opt_rust_path(path: &Path, cost_mode: &str) -> Result<Vec<RustSourceOptReport>, String> {
    if path.is_file() {
        return Ok(vec![opt_rust_source_file(path, cost_mode)?]);
    }
    if !path.is_dir() {
        return Err(format!("Path not found: {}", path.display()));
    }
    let mut files = Vec::new();
    collect_rs_files_recursive(path, 0, &mut files);
    files.sort();
    if files.len() < 4 {
        let mut reports = Vec::with_capacity(files.len());
        for f in files {
            if let Ok(r) = opt_rust_source_file(&f, cost_mode) {
                reports.push(r);
            }
        }
        return Ok(reports);
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(files.len());
    let next_idx = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, RustSourceOptReport)>> =
        Mutex::new(Vec::with_capacity(files.len()));
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| loop {
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                if i >= files.len() {
                    break;
                }
                if let Ok(rep) = opt_rust_source_file(&files[i], cost_mode) {
                    if let Ok(mut g) = results.lock() {
                        g.push((i, rep));
                    }
                }
            });
        }
    });
    let mut ordered = results.into_inner().unwrap_or_default();
    ordered.sort_by_key(|(i, _)| *i);
    Ok(ordered.into_iter().map(|(_, r)| r).collect())
}

pub fn format_opt_rs_batch_report(reports: &[RustSourceOptReport]) -> String {
    if reports.len() == 1 {
        return format_opt_rs_report(&reports[0]);
    }
    let total_lines: usize = reports.iter().map(|r| r.lines_scanned).sum();
    let total_parsed: usize = reports.iter().map(|r| r.candidates_checked).sum();
    let total_wins: usize = reports.iter().map(|r| r.hits.len()).sum();
    let total_fm: usize = reports.iter().map(|r| r.fastmod_candidates.len()).sum();
    let mut s = String::with_capacity(1024);
    let _ = writeln!(
        s,
        "=== RustBoost v{} E-Graph Directory Scan ===",
        RUST_BOOST_VERSION
    );
    let _ = writeln!(
        s,
        "Files: {} | lines={} | parsed_exprs={} | certified_wins={} | fastmod_hits={}",
        reports.len(),
        total_lines,
        total_parsed,
        total_wins,
        total_fm
    );
    for r in reports {
        if !r.hits.is_empty() || !r.fastmod_candidates.is_empty() {
            let _ = write!(s, "{}", format_opt_rs_report(r));
        }
    }
    s
}

pub fn format_opt_rs_report(r: &RustSourceOptReport) -> String {
    let mut s = String::with_capacity(512);
    let _ = writeln!(
        s,
        "=== RustBoost v{} E-Graph Source Scan ({}) ===",
        RUST_BOOST_VERSION, r.cost_model
    );
    let _ = writeln!(
        s,
        "File: {} | lines={} | parsed_exprs={} | certified_wins={} | fastmod_hits={}",
        r.path,
        r.lines_scanned,
        r.candidates_checked,
        r.hits.len(),
        r.fastmod_candidates.len()
    );
    for h in &r.hits {
        let _ = writeln!(
            s,
            "  [EGRAPH] L{}: {}  ==>  {}  (cost {} -> {}, -{:.1}%, cert={})",
            h.line, h.orig_expr, h.opt_expr, h.cost_before, h.cost_after, h.saved_pct, h.cert_method
        );
    }
    for fm in r.fastmod_candidates.iter().take(24) {
        let _ = writeln!(
            s,
            "  [FASTMOD] L{}: `% {}` -> consider rust_boost_rt::FastModU32::new({})  | {}",
            fm.line, fm.divisor, fm.divisor, fm.snippet
        );
    }
    if r.fastmod_candidates.len() > 24 {
        let _ = writeln!(
            s,
            "  ... {} additional FastMod candidates omitted",
            r.fastmod_candidates.len() - 24
        );
    }
    if r.hits.is_empty() && r.fastmod_candidates.is_empty() {
        let _ = writeln!(s, "  No additional certified simplifications found.");
    }
    s
}

// ============================================================================
// Stage 4A: Parallel QD=6 Win32 PrefetchVirtualMemory Build Pre-Warmer
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct PrewarmReport {
    pub files_found: usize,
    pub files_warmed: usize,
    pub budget_mb: u64,
    pub warmed_mb: f64,
    pub prefetch_api_hits: usize,
    pub worker_threads: usize,
    pub elapsed_ms: f64,
    pub throughput_mb_s: f64,
}

fn collect_hot_files(project_dir: &Path, budget_bytes: u64) -> Vec<(PathBuf, u64)> {
    let audit = probe_rust_boost_host(None);
    // (tier, path, size, mtime): tier 0 = toolchain binaries/std, tier 1 = project .rlibs.
    let mut found: Vec<(u8, PathBuf, u64, SystemTime)> = Vec::new();
    let rustc_name = exe_name("rustc").to_ascii_lowercase();
    let lld_name = exe_name("rust-lld");

    if !audit.sysroot.is_empty() {
        let sys = PathBuf::from(&audit.sysroot);
        let bin_dir = sys.join("bin");
        if let Ok(rd) = fs::read_dir(&bin_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                let hot = name == rustc_name
                    || name == "rustc"
                    || name.starts_with("rustc_driver")
                    || name.starts_with("librustc_driver")
                    || name.starts_with("llvm")
                    || name.starts_with("libllvm")
                    || name.starts_with("std-");
                if hot && p.is_file() {
                    if let Ok(meta) = ent.metadata() {
                        found.push((0, p, meta.len(), meta.modified().unwrap_or(UNIX_EPOCH)));
                    }
                }
            }
        }
        let rustlib_host = sys.join("lib").join("rustlib").join(&audit.host_triple);
        let lld = rustlib_host.join("bin").join(&lld_name);
        if let Ok(meta) = fs::metadata(&lld) {
            found.push((0, lld, meta.len(), meta.modified().unwrap_or(UNIX_EPOCH)));
        }
        let lib_dir = rustlib_host.join("lib");
        if let Ok(rd) = fs::read_dir(&lib_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                if (name.starts_with("libstd-") || name.starts_with("libcore-") || name.starts_with("liballoc-"))
                    && name.ends_with(".rlib")
                {
                    if let Ok(meta) = ent.metadata() {
                        found.push((0, p, meta.len(), meta.modified().unwrap_or(UNIX_EPOCH)));
                    }
                }
            }
        }
    }

    let mut dep_dirs = vec![
        project_dir.join("target/release/deps"),
        project_dir.join("target/debug/deps"),
    ];
    if let Ok(td) = std::env::var("CARGO_TARGET_DIR") {
        if !td.trim().is_empty() {
            let tdp = PathBuf::from(td);
            dep_dirs.push(tdp.join("release/deps"));
            dep_dirs.push(tdp.join("debug/deps"));
        }
    }
    for deps in dep_dirs {
        if let Ok(rd) = fs::read_dir(&deps) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().map(|e| e == "rlib").unwrap_or(false) {
                    if let Ok(meta) = ent.metadata() {
                        found.push((1, p, meta.len(), meta.modified().unwrap_or(UNIX_EPOCH)));
                    }
                }
            }
        }
    }

    // Toolchain first (tier 0), then newest project artifacts (tier 1).
    found.sort_by_key(|item| (item.0, Reverse(item.3)));
    let mut selected = Vec::new();
    let mut total = 0u64;
    for (_, p, sz, _) in found {
        if sz == 0 || total >= budget_bytes {
            break;
        }
        let take = sz.min(budget_bytes - total);
        total = total.saturating_add(take);
        selected.push((p, take));
    }
    selected
}

/// Pre-warms active Rust toolchain & project `.rlib`s into Windows Standby RAM (`QD=6`).
pub fn prewarm_rust_toolchain_and_project(project_dir: &Path, budget_mb: u64) -> PrewarmReport {
    let budget_mb = budget_mb.clamp(16, 4096);
    let budget_bytes = budget_mb * 1024 * 1024;
    let items = collect_hot_files(project_dir, budget_bytes);
    let files_found = items.len();
    let workers = 6usize.min(files_found.max(1));

    let next_idx = AtomicUsize::new(0);
    let warmed_files = AtomicUsize::new(0);
    let warmed_bytes = AtomicU64::new(0);
    let api_hits = AtomicUsize::new(0);

    let t0 = Instant::now();
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| loop {
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                if i >= items.len() {
                    break;
                }
                let (ref path, cap) = items[i];
                #[cfg(windows)]
                if let Some((b, hit)) = prefetch_file_standby_win32(path, cap) {
                    warmed_files.fetch_add(1, Ordering::Relaxed);
                    warmed_bytes.fetch_add(b, Ordering::Relaxed);
                    if hit {
                        api_hits.fetch_add(1, Ordering::Relaxed);
                    }
                }
                #[cfg(not(windows))]
                {
                    if let Ok(buf) = fs::read(path) {
                        warmed_files.fetch_add(1, Ordering::Relaxed);
                        warmed_bytes.fetch_add((buf.len() as u64).min(cap), Ordering::Relaxed);
                    }
                }
            });
        }
    });
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.01);
    let total_mb = (warmed_bytes.load(Ordering::Relaxed) as f64) / (1024.0 * 1024.0);
    let throughput_mb_s = total_mb / (elapsed_ms / 1000.0);

    PrewarmReport {
        files_found,
        files_warmed: warmed_files.load(Ordering::Relaxed),
        budget_mb,
        warmed_mb: total_mb,
        prefetch_api_hits: api_hits.load(Ordering::Relaxed),
        worker_threads: workers,
        elapsed_ms,
        throughput_mb_s,
    }
}

pub fn format_prewarm_report(r: &PrewarmReport) -> String {
    format!(
        "=== RustBoost v{} Standby RAM Pre-Warmer (QD={}) ===\n\
         Files warmed     : {} / {} (budget={} MiB)\n\
         Standby loaded   : {:.2} MiB in {:.2} ms ({:.1} MiB/s)\n\
         PrefetchVM hits  : {}\n",
        RUST_BOOST_VERSION,
        r.worker_threads,
        r.files_warmed,
        r.files_found,
        r.budget_mb,
        r.warmed_mb,
        r.elapsed_ms,
        r.throughput_mb_s,
        r.prefetch_api_hits
    )
}

// ============================================================================
// Stage 4B: Real A/B Link-Time & `llvm-objdump` Machine-Code Verification
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct DisasmStats {
    pub label: String,
    pub total_insns: usize,
    pub fma_insns: usize,
    pub avx_insns: usize,
    pub bmi2_insns: usize,
    pub div_insns: usize,
    pub fastmod_div_insns: usize,
    pub stdmod_div_insns: usize,
}

#[derive(Clone, Debug, Default)]
pub struct RustBoostMeasureReport {
    pub host_triple: String,
    pub baseline_link_ms: u128,
    pub lld_link_ms: u128,
    pub link_speedup_x: f64,
    pub baseline_exe_bytes: u64,
    pub lld_exe_bytes: u64,
    pub lld_available: bool,
    pub objdump_available: bool,
    pub baseline_disasm: DisasmStats,
    pub tuned_disasm: DisasmStats,
    pub note: String,
}

fn gen_link_heavy_lib_rs() -> String {
    let mut s = String::from("use std::collections::HashMap;\n");
    for i in 0..16 {
        let _ = writeln!(
            s,
            "#[inline(never)] pub fn dead_unused_{i}(x: u64) -> u64 {{ x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left({} ) ^ 0xDEAD_BEEF_{i:04X} }}",
            (i % 31) + 1
        );
    }
    for i in 0..128 {
        let _ = writeln!(
            s,
            "#[inline(never)] pub fn k_{i}(x: u64) -> String {{ let mut m = HashMap::new(); m.insert(x, format!(\"k_{i}_{{x}}\")); m.get(&x).cloned().unwrap_or_default() }}"
        );
    }
    s.push_str("pub fn run_all() -> usize { let mut acc = 0usize; ");
    for i in 0..128 {
        let _ = writeln!(s, "acc += k_{i}({i}).len();");
    }
    s.push_str("acc }\n");
    s
}

const LINK_MAIN_RS: &str = "extern crate rb_link_heavy;\nfn main() { println!(\"{}\", rb_link_heavy::run_all()); }\n";

const DISASM_PROBE_RS: &str = r#"
#[no_mangle]
#[inline(never)]
pub extern "C" fn rb_fma_kernel(a: *const f32, b: *const f32, c: *const f32, out: *mut f32, n: usize) {
    unsafe {
        let mut i = 0;
        while i < n {
            let x = *a.add(i);
            let y = *b.add(i);
            let z = *c.add(i);
            *out.add(i) = x.mul_add(y, z);
            i += 1;
        }
    }
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn rb_fastmod_kernel(n: u32) -> u32 {
    const D: u32 = 65521;
    const M: u64 = (u64::MAX / (D as u64)).wrapping_add(1);
    let low = M.wrapping_mul(n as u64);
    (((low as u128) * (D as u128)) >> 64) as u32
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn rb_stdmod_kernel(n: u32, d: u32) -> u32 {
    n % d
}

#[no_mangle]
#[inline(never)]
pub extern "C" fn rb_morton_kernel(x: u32, y: u32) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    unsafe {
        return core::arch::x86_64::_pdep_u64(x as u64, 0x5555_5555_5555_5555)
            | core::arch::x86_64::_pdep_u64(y as u64, 0xAAAA_AAAA_AAAA_AAAA);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let mut a = x as u64;
        a = (a | (a << 16)) & 0x0000_FFFF_0000_FFFF;
        a = (a | (a << 8)) & 0x00FF_00FF_00FF_00FF;
        a = (a | (a << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
        a = (a | (a << 2)) & 0x3333_3333_3333_3333;
        let a = (a | (a << 1)) & 0x5555_5555_5555_5555;
        let mut b = y as u64;
        b = (b | (b << 16)) & 0x0000_FFFF_0000_FFFF;
        b = (b | (b << 8)) & 0x00FF_00FF_00FF_00FF;
        b = (b | (b << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
        b = (b | (b << 2)) & 0x3333_3333_3333_3333;
        let b = (b | (b << 1)) & 0x5555_5555_5555_5555;
        a | (b << 1)
    }
}
"#;

fn run_rustc_silent(args: &[String]) -> Option<u128> {
    let t0 = Instant::now();
    let mut cmd = Command::new(active_rustc_bin());
    cmd.args(args);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(t0.elapsed().as_millis().max(1))
}

pub fn count_disasm_insns(objdump: &Path, obj_path: &Path, label: &str) -> DisasmStats {
    let mut st = DisasmStats {
        label: label.to_string(),
        ..Default::default()
    };
    let mut cmd = Command::new(objdump);
    cmd.arg("-d").arg(obj_path);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let Ok(out) = cmd.output() else {
        return st;
    };
    if !out.status.success() {
        return st;
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    let mut cur_fn = String::new();
    for line in txt.lines() {
        let t = line.trim();
        if t.ends_with(':') && t.contains('<') && t.contains('>') {
            cur_fn = t.to_ascii_lowercase();
            continue;
        }
        let Some(colon) = t.find(':') else {
            continue;
        };
        if colon == 0 || !t[..colon].chars().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        // Instruction line format: `<addr>: <hex bytes>\t<mnemonic>\t<operands>`
        let parts: Vec<&str> = t.split('\t').collect();
        let Some(insn_part) = parts.get(1) else {
            continue;
        };
        let Some(mnem) = insn_part.split_whitespace().next() else {
            continue;
        };
        let m = mnem.to_ascii_lowercase();
        let insn_lower = insn_part.to_ascii_lowercase();
        st.total_insns += 1;
        if m.starts_with("vfmadd")
            || m.starts_with("vfnmadd")
            || m.starts_with("vfmsub")
            || m == "fmadd"
            || m == "fmsub"
            || m == "fnmadd"
            || m == "fmla"
        {
            st.fma_insns += 1;
        }
        if m.starts_with("vmov")
            || m.starts_with("vmul")
            || m.starts_with("vadd")
            || m.starts_with("vsub")
            || m.starts_with("vpxor")
            || m.starts_with("vpshuf")
            || ((m == "fadd" || m == "fmul")
                && (insn_lower.contains(".4s") || insn_lower.contains(".2d")))
        {
            st.avx_insns += 1;
        }
        if m.starts_with("pdep") || m.starts_with("pext") || m.starts_with("mulx") {
            st.bmi2_insns += 1;
        }
        if matches!(
            m.as_str(),
            "div"
                | "divb"
                | "divw"
                | "divl"
                | "divq"
                | "idiv"
                | "idivb"
                | "idivw"
                | "idivl"
                | "idivq"
                | "udiv"
                | "sdiv"
        ) {
            st.div_insns += 1;
            if cur_fn.contains("fastmod") {
                st.fastmod_div_insns += 1;
            } else if cur_fn.contains("stdmod") {
                st.stdmod_div_insns += 1;
            }
        }
    }
    st
}

fn measure_median_ms(args: &[String], trials: usize) -> Option<u128> {
    // 1 warmup run to neutralize cold OS cache & first-run AV scanning skew.
    run_rustc_silent(args)?;
    let mut times = Vec::with_capacity(trials);
    for _ in 0..trials {
        times.push(run_rustc_silent(args)?);
    }
    times.sort_unstable();
    Some(times[times.len() / 2])
}

/// Runs a fair pre-compiled `.rlib` A/B link-time benchmark + `llvm-objdump` instruction audit.
pub fn measure_ab_link_and_disasm(_project_dir: &Path) -> Result<RustBoostMeasureReport, String> {
    let audit = probe_rust_boost_host(None);
    if !audit.rustc_present {
        return Err("rustc not found in PATH".to_string());
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("rb_measure_{pid}_{stamp}"));
    fs::create_dir_all(&dir).map_err(|e| format!("create temp dir: {e}"))?;

    let ext = std::env::consts::EXE_SUFFIX;
    let obj_ext = if cfg!(windows) { "obj" } else { "o" };
    let heavy_rs = dir.join("rb_link_heavy.rs");
    let heavy_rlib = dir.join("librb_link_heavy.rlib");
    let main_rs = dir.join("link_main.rs");
    let exe_base = dir.join(format!("probe_base{ext}"));
    let exe_lld = dir.join(format!("probe_lld{ext}"));
    let dis_rs = dir.join("disasm_probe.rs");
    let obj_base = dir.join(format!("dis_base.{obj_ext}"));
    let obj_tuned = dir.join(format!("dis_tuned.{obj_ext}"));
    fs::write(&heavy_rs, gen_link_heavy_lib_rs()).map_err(|e| format!("write heavy lib: {e}"))?;
    fs::write(&main_rs, LINK_MAIN_RS).map_err(|e| format!("write main probe: {e}"))?;
    fs::write(&dis_rs, DISASM_PROBE_RS).map_err(|e| format!("write disasm probe: {e}"))?;

    let mut rep = RustBoostMeasureReport {
        host_triple: audit.host_triple.clone(),
        objdump_available: audit.llvm_objdump_available,
        ..Default::default()
    };

    // Pre-compile heavy helper rlib ONCE so A/B measures link + GC overhead, not rustc codegen.
    let lib_args = vec![
        "--edition=2021".to_string(),
        "--crate-type=rlib".to_string(),
        "--crate-name=rb_link_heavy".to_string(),
        "-C".to_string(),
        "codegen-units=16".to_string(),
        "-o".to_string(),
        heavy_rlib.to_string_lossy().to_string(),
        heavy_rs.to_string_lossy().to_string(),
    ];
    let extern_arg = format!("rb_link_heavy={}", heavy_rlib.to_string_lossy());
    if run_rustc_silent(&lib_args).is_some() {
        let base_args = vec![
            "--edition=2021".to_string(),
            "--crate-type=bin".to_string(),
            "--extern".to_string(),
            extern_arg.clone(),
            "-o".to_string(),
            exe_base.to_string_lossy().to_string(),
            main_rs.to_string_lossy().to_string(),
        ];
        if let Some(ms) = measure_median_ms(&base_args, 3) {
            rep.baseline_link_ms = ms;
            rep.baseline_exe_bytes = fs::metadata(&exe_base).map(|m| m.len()).unwrap_or(0);
        }

        let gc_flags = base_gc_flags_for_host(&audit.host_triple);
        let mut lld_measured = false;
        // Prefer built-in `-C linker-features=+lld` if supported on this toolchain.
        let mut t1_args = vec![
            "--edition=2021".to_string(),
            "--crate-type=bin".to_string(),
            "--extern".to_string(),
            extern_arg.clone(),
            "-C".to_string(),
            "linker-features=+lld".to_string(),
        ];
        t1_args.extend(gc_flags.iter().cloned());
        t1_args.push("-o".to_string());
        t1_args.push(exe_lld.to_string_lossy().to_string());
        t1_args.push(main_rs.to_string_lossy().to_string());
        if let Some(ms) = measure_median_ms(&t1_args, 3) {
            rep.lld_available = true;
            rep.lld_link_ms = ms;
            rep.lld_exe_bytes = fs::metadata(&exe_lld).map(|m| m.len()).unwrap_or(0);
            lld_measured = true;
        }
        if !lld_measured {
            if let Some((lld_path, host)) = resolve_active_rust_lld() {
                let mut lld_args = vec![
                    "--edition=2021".to_string(),
                    "--crate-type=bin".to_string(),
                    "--extern".to_string(),
                    extern_arg,
                    "-C".to_string(),
                    format!("linker={}", lld_path.to_string_lossy().replace('\\', "/")),
                    "-C".to_string(),
                    lld_flavor_for_host(&host).to_string(),
                ];
                lld_args.extend(base_gc_flags_for_host(&host));
                lld_args.push("-o".to_string());
                lld_args.push(exe_lld.to_string_lossy().to_string());
                lld_args.push(main_rs.to_string_lossy().to_string());
                if let Some(ms) = measure_median_ms(&lld_args, 3) {
                    rep.lld_available = true;
                    rep.lld_link_ms = ms;
                    rep.lld_exe_bytes = fs::metadata(&exe_lld).map(|m| m.len()).unwrap_or(0);
                }
            }
        }
        if rep.lld_available && rep.baseline_link_ms > 0 {
            rep.link_speedup_x = (rep.baseline_link_ms as f64) / (rep.lld_link_ms as f64);
        }
    } else {
        rep.note = "failed to compile rb_link_heavy.rlib".to_string();
    }

    // Real llvm-objdump disassembly comparison (cross-arch: x86_64 vs aarch64/other).
    if audit.llvm_objdump_available {
        let objdump = PathBuf::from(&audit.llvm_objdump_path);
        let (base_cpu, tuned_cpu) = if audit.host_triple.starts_with("x86_64") {
            let t = if audit.isa_tier == "x86-64-v4" || audit.isa_tier == "x86-64-v3" {
                "x86-64-v3"
            } else {
                "native"
            };
            ("x86-64", t)
        } else {
            ("generic", "native")
        };
        let b_obj_args = vec![
            "--edition=2021".to_string(),
            "--crate-type=lib".to_string(),
            "-C".to_string(),
            "opt-level=3".to_string(),
            "-C".to_string(),
            format!("target-cpu={base_cpu}"),
            "--emit=obj".to_string(),
            "-o".to_string(),
            obj_base.to_string_lossy().to_string(),
            dis_rs.to_string_lossy().to_string(),
        ];
        let t_obj_args = vec![
            "--edition=2021".to_string(),
            "--crate-type=lib".to_string(),
            "-C".to_string(),
            "opt-level=3".to_string(),
            "-C".to_string(),
            format!("target-cpu={tuned_cpu}"),
            "--emit=obj".to_string(),
            "-o".to_string(),
            obj_tuned.to_string_lossy().to_string(),
            dis_rs.to_string_lossy().to_string(),
        ];
        if run_rustc_silent(&b_obj_args).is_some() {
            rep.baseline_disasm = count_disasm_insns(&objdump, &obj_base, base_cpu);
        }
        if run_rustc_silent(&t_obj_args).is_some() {
            rep.tuned_disasm = count_disasm_insns(&objdump, &obj_tuned, tuned_cpu);
        }
    } else if rep.note.is_empty() {
        rep.note = "llvm-objdump not found (run: rustup component add llvm-tools)".to_string();
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(rep)
}

pub fn format_measure_report(r: &RustBoostMeasureReport) -> String {
    let mut s = String::with_capacity(512);
    let _ = writeln!(s, "=== RustBoost v{} A/B Link & Machine-Code Measure ===", RUST_BOOST_VERSION);
    let _ = writeln!(s, "Host triple       : {}", r.host_triple);
    if r.lld_available {
        let saved = r.baseline_exe_bytes as i64 - r.lld_exe_bytes as i64;
        let pct = if r.baseline_exe_bytes > 0 {
            (saved as f64) * 100.0 / (r.baseline_exe_bytes as f64)
        } else {
            0.0
        };
        let _ = writeln!(
            s,
            "Link time (128 fn): baseline={} ms ({} B) | rust-lld+GC={} ms ({} B, {:+} B / {:.1}%) | speedup={:.2}x",
            r.baseline_link_ms,
            r.baseline_exe_bytes,
            r.lld_link_ms,
            r.lld_exe_bytes,
            -saved,
            pct,
            r.link_speedup_x
        );
    } else {
        let _ = writeln!(
            s,
            "Link time (128 fn): baseline={} ms ({} B) | rust-lld=unavailable",
            r.baseline_link_ms, r.baseline_exe_bytes
        );
    }
    if r.objdump_available {
        let _ = writeln!(
            s,
            "Disasm [{}]   : insns={} | fma={} | simd/avx={} | bmi2={} | div/idiv={} (fastmod_div={} vs stdmod_div={})",
            r.baseline_disasm.label,
            r.baseline_disasm.total_insns,
            r.baseline_disasm.fma_insns,
            r.baseline_disasm.avx_insns,
            r.baseline_disasm.bmi2_insns,
            r.baseline_disasm.div_insns,
            r.baseline_disasm.fastmod_div_insns,
            r.baseline_disasm.stdmod_div_insns
        );
        let _ = writeln!(
            s,
            "Disasm [{}]: insns={} | fma={} | simd/avx={} | bmi2={} | div/idiv={} (fastmod_div={} vs stdmod_div={})",
            r.tuned_disasm.label,
            r.tuned_disasm.total_insns,
            r.tuned_disasm.fma_insns,
            r.tuned_disasm.avx_insns,
            r.tuned_disasm.bmi2_insns,
            r.tuned_disasm.div_insns,
            r.tuned_disasm.fastmod_div_insns,
            r.tuned_disasm.stdmod_div_insns
        );
    } else if !r.note.is_empty() {
        let _ = writeln!(s, "Disasm            : {}", r.note);
    }
    s
}

pub fn format_opt_rs_batch_json(reports: &[RustSourceOptReport]) -> String {
    let mut files = String::new();
    for (ri, r) in reports.iter().enumerate() {
        if ri > 0 { files.push(','); }
        let mut hits = String::new();
        for (hi, h) in r.hits.iter().enumerate() {
            if hi > 0 { hits.push(','); }
            let _ = write!(
                hits,
                "{{\"line\":{},\"orig\":\"{}\",\"opt\":\"{}\",\"cost_before\":{},\"cost_after\":{},\"saved_pct\":{:.2},\"cert\":\"{}\"}}",
                h.line, json_escape(&h.orig_expr), json_escape(&h.opt_expr),
                h.cost_before, h.cost_after, h.saved_pct, json_escape(&h.cert_method)
            );
        }
        let mut fms = String::new();
        for (fi, fm) in r.fastmod_candidates.iter().enumerate() {
            if fi > 0 { fms.push(','); }
            let _ = write!(
                fms,
                "{{\"line\":{},\"divisor\":{},\"snippet\":\"{}\"}}",
                fm.line, fm.divisor, json_escape(&fm.snippet)
            );
        }
        let _ = write!(
            files,
            "{{\"path\":\"{}\",\"cost_model\":\"{}\",\"lines_scanned\":{},\"candidates_checked\":{},\"hits\":[{}],\"fastmod_candidates\":[{}]}}",
            json_escape(&r.path), json_escape(&r.cost_model), r.lines_scanned, r.candidates_checked, hits, fms
        );
    }
    format!(
        "{{\"version\":\"{}\",\"files_scanned\":{},\"reports\":[{}]}}\n",
        json_escape(RUST_BOOST_VERSION), reports.len(), files
    )
}

pub fn format_prewarm_json(r: &PrewarmReport) -> String {
    format!(
        "{{\"version\":\"{}\",\"files_found\":{},\"files_warmed\":{},\"budget_mb\":{},\"warmed_mb\":{:.2},\"prefetch_api_hits\":{},\"worker_threads\":{},\"elapsed_ms\":{:.2},\"throughput_mb_s\":{:.2}}}\n",
        json_escape(RUST_BOOST_VERSION), r.files_found, r.files_warmed, r.budget_mb,
        r.warmed_mb, r.prefetch_api_hits, r.worker_threads, r.elapsed_ms, r.throughput_mb_s
    )
}

fn disasm_stats_json(d: &DisasmStats) -> String {
    format!(
        "{{\"label\":\"{}\",\"total_insns\":{},\"fma_insns\":{},\"avx_insns\":{},\"bmi2_insns\":{},\"div_insns\":{},\"fastmod_div_insns\":{},\"stdmod_div_insns\":{}}}",
        json_escape(&d.label), d.total_insns, d.fma_insns, d.avx_insns, d.bmi2_insns,
        d.div_insns, d.fastmod_div_insns, d.stdmod_div_insns
    )
}

pub fn format_measure_json(r: &RustBoostMeasureReport) -> String {
    format!(
        "{{\"version\":\"{}\",\"host_triple\":\"{}\",\"lld_available\":{},\"baseline_link_ms\":{},\"lld_link_ms\":{},\"link_speedup_x\":{:.4},\"baseline_exe_bytes\":{},\"lld_exe_bytes\":{},\"objdump_available\":{},\"baseline_disasm\":{},\"tuned_disasm\":{},\"note\":\"{}\"}}\n",
        json_escape(RUST_BOOST_VERSION), json_escape(&r.host_triple), r.lld_available,
        r.baseline_link_ms, r.lld_link_ms, r.link_speedup_x, r.baseline_exe_bytes,
        r.lld_exe_bytes, r.objdump_available, disasm_stats_json(&r.baseline_disasm),
        disasm_stats_json(&r.tuned_disasm), json_escape(&r.note)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_rs_finds_certified_egraph_and_fastmod_hits() {
        let path = std::env::temp_dir().join(format!("rb_opt_rs_ut_{}.rs", std::process::id()));
        let sample = r#"
fn demo(x: u64, n: u32) -> u32 {
    // ignore ((x * 1) + 0) + ((x * 1) + 0)
    let _s = "((x * 1) + 0)";
    let a = ((x * 1u64) + 0u64) + ((x * 1u64) + 0u64);
    let _b = a % 65521;
    let _c = n % 8;
    n % 13
}
"#;
        fs::write(&path, sample).expect("write temp rs");
        let rep = opt_rust_source_file(&path, "fma").expect("opt-rs");
        let _ = fs::remove_file(&path);

        assert!(!rep.hits.is_empty(), "expected at least one certified E-Graph win");
        assert!(rep.fastmod_candidates.iter().any(|c| c.divisor == 65521));
        assert!(rep.fastmod_candidates.iter().any(|c| c.divisor == 13));
        assert!(!rep.fastmod_candidates.iter().any(|c| c.divisor == 8));
    }

    #[test]
    fn opt_rs_skips_raw_strings_and_nested_block_comments() {
        let path = std::env::temp_dir().join(format!("rb_opt_rs_raw_{}.rs", std::process::id()));
        let sample = r###"
const RAW: &str = r#"
let x = ((a * 1) + 0) + ((a * 1) + 0);
let y = n % 13;
"#;
/* outer comment /* nested ((z * 1) + 0) + ((z * 1) + 0) */ still comment % 17 */
fn clean(x: f32) -> f32 {
    x.mul_add(1.0f32, 0.0_f64 as f32)
}
"###;
        fs::write(&path, sample).expect("write raw temp rs");
        let rep = opt_rust_source_file(&path, "fma").expect("opt-rs raw");
        let _ = fs::remove_file(&path);

        assert!(rep.hits.is_empty(), "expected zero false hits, got {:?}", rep.hits);
        assert!(
            rep.fastmod_candidates.is_empty(),
            "expected zero false fastmod hits, got {:?}",
            rep.fastmod_candidates
        );
    }

    #[test]
    fn opt_rs_handles_multiline_strings_c_raw_and_float_mod_safely() {
        let path = std::env::temp_dir().join(format!("rb_opt_rs_ml_{}.rs", std::process::id()));
        let sample = r###"
const ML: &str = "
let a = ((x * 1) + 0) + ((x * 1) + 0);
let b = n % 13;
";
const CR: &core::ffi::CStr = cr#"n % 17; ((x * 1) + 0) + ((x * 1) + 0)"#;
fn mod_cases(x: f32, n: u32, s: i32, w: u64) -> u32 {
    let _f1 = x % 3.5;
    let _f2 = x % 360.0;
    let _f3 = x % 13f32;
    let _s1 = s % 13i32;
    let _w1 = w % 13u64;
    let _h1 = n % 0x13;
    let _p1 = n % 8u32;
    let _ok1 = n % 13;
    let _ok2 = n % 65521u32;
    let _ok3 = (n as usize) % 17usize;
    _ok1 + _ok2 + (_ok3 as u32)
}
"###;
        fs::write(&path, sample).expect("write ml");
        let rep = opt_rust_source_file(&path, "fma").expect("opt-rs ml");
        let _ = fs::remove_file(&path);

        assert!(rep.hits.is_empty(), "false egraph hits: {:?}", rep.hits);
        let divs: Vec<u32> = rep.fastmod_candidates.iter().map(|c| c.divisor).collect();
        assert_eq!(divs, vec![13, 65521, 17], "unexpected fastmod divs: {divs:?}");
    }

    #[test]
    fn opt_rs_parallel_dir_scan_is_deterministic_and_json_safe() {
        let dir = std::env::temp_dir().join(format!("rb_opt_rs_dir_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        for i in 0..6 {
            fs::write(
                dir.join(format!("f{i}.rs")),
                format!("fn f{i}(n: u32) -> u32 {{ n % {} }}\n", 3 + i * 2),
            )
            .expect("write");
        }
        let reps = opt_rust_path(&dir, "fma").expect("dir scan");
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(reps.len(), 6);
        let names: Vec<String> = reps
            .iter()
            .map(|r| {
                Path::new(&r.path)
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default()
            })
            .collect();
        assert_eq!(names, vec!["f0.rs", "f1.rs", "f2.rs", "f3.rs", "f4.rs", "f5.rs"]);
        let j = format_opt_rs_batch_json(&reps);
        assert!(j.starts_with('{') && j.contains("\"files_scanned\":6") && j.contains("\"fastmod_candidates\":["));
    }

    #[test]
    fn normalize_expr_for_egraph_handles_multibyte_utf8_before_sqrt() {
        let out = normalize_expr_for_egraph("/* αβγδ — π */ x.sqrt()");
        assert!(out.contains("sqrt(x)"), "unexpected output: {out}");
    }
}

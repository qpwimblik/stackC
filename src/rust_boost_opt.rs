//! RustBoost v2.0.0 — Stages 2 & 4 Engine:
//! - Stage 2 (`opt-rs`): Real Rust-source E-Graph superoptimizer + `FastModU32` detector.
//! - Stage 4A (`prewarm`): Parallel `QD=6` Win32 `PrefetchVirtualMemory` Standby RAM pre-warmer.
//! - Stage 4B (`measure`): Real A/B link-time benchmark + `llvm-objdump` instruction counter.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! Module `fan_out = 4`: `crate::deep_egraph`, `crate::deep_egraph_opt`, `crate::deep_hw`,
//! `crate::rust_boost_core`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::deep_egraph::{eg_parse_expr, egraph_saturate_and_extract, EgCostModel};
use crate::deep_egraph_opt::eg_verify_certified;
use crate::deep_hw::prefetch_file_standby_win32;
use crate::rust_boost_core::{
    active_rustc_bin, probe_rust_boost_host, resolve_active_rust_lld, RUST_BOOST_VERSION,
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

fn strip_comments_and_strings(src: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut block_depth = 0usize;
    let mut raw_hashes: Option<usize> = None;
    for (idx, line) in src.lines().enumerate() {
        let bytes = line.as_bytes();
        let mut clean = String::with_capacity(line.len());
        let mut i = 0usize;
        let mut in_str = false;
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
            // Detect Rust raw strings: r"...", r#"..."#, r##"..."## (and br"...", br#"..."#)
            let prev_is_ident =
                i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if bytes[i] == b'r'
                && (!prev_is_ident
                    || (i > 0
                        && bytes[i - 1] == b'b'
                        && (i == 1
                            || !(bytes[i - 2].is_ascii_alphanumeric() || bytes[i - 2] == b'_'))))
            {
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

fn normalize_rust_expr_for_egraph(raw: &str) -> String {
    let mut s = raw.trim().trim_end_matches(';').trim().to_string();
    // Rewrite simple `ident.sqrt()`, `ident.abs()`, `ident.asinh()` to functional form.
    for method in ["sqrt", "abs", "asinh", "sinh", "cosh"] {
        let pat = format!(".{method}()");
        while let Some(pos) = s.find(&pat) {
            let before = &s[..pos];
            let start = before
                .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .map(|p| p + 1)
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

fn find_fastmod_candidates(line_no: usize, line: &str) -> Vec<FastModCandidate> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && (i + 1 >= bytes.len() || bytes[i + 1] != b'=') {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let start = j;
            while j < bytes.len() && (bytes[j].is_ascii_digit() || bytes[j] == b'_') {
                j += 1;
            }
            if j > start {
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
                i = j;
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

    let cleaned = strip_comments_and_strings(&src);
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
        let norm = normalize_rust_expr_for_egraph(raw_expr);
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

fn collect_rs_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if p.is_dir() {
            if matches!(name.as_str(), "target" | ".git" | "node_modules" | ".cargo") {
                continue;
            }
            collect_rs_files_recursive(&p, out);
        } else if p.extension().map(|e| e.eq_ignore_ascii_case("rs")).unwrap_or(false) {
            out.push(p);
        }
    }
}

/// Scans a single `.rs` file or recursively scans all `.rs` files in a directory.
pub fn opt_rust_path(path: &Path, cost_mode: &str) -> Result<Vec<RustSourceOptReport>, String> {
    if path.is_file() {
        return Ok(vec![opt_rust_source_file(path, cost_mode)?]);
    }
    if !path.is_dir() {
        return Err(format!("Path not found: {}", path.display()));
    }
    let mut files = Vec::new();
    collect_rs_files_recursive(path, &mut files);
    files.sort();
    let mut reports = Vec::with_capacity(files.len());
    for f in files {
        if let Ok(r) = opt_rust_source_file(&f, cost_mode) {
            reports.push(r);
        }
    }
    Ok(reports)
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
    let mut found: Vec<(PathBuf, u64, SystemTime)> = Vec::new();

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
                let hot = name == "rustc.exe"
                    || name.starts_with("rustc_driver")
                    || name.starts_with("llvm")
                    || name.starts_with("std-");
                if hot && p.is_file() {
                    if let Ok(meta) = ent.metadata() {
                        let mt = meta.modified().unwrap_or(UNIX_EPOCH);
                        found.push((p, meta.len(), mt));
                    }
                }
            }
        }
        let rustlib_host = sys.join("lib").join("rustlib").join(&audit.host_triple);
        let lld = rustlib_host.join("bin").join("rust-lld.exe");
        if let Ok(meta) = fs::metadata(&lld) {
            found.push((lld, meta.len(), meta.modified().unwrap_or(UNIX_EPOCH)));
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
                        found.push((p, meta.len(), meta.modified().unwrap_or(UNIX_EPOCH)));
                    }
                }
            }
        }
    }

    for sub in ["target/release/deps", "target/debug/deps"] {
        let deps = project_dir.join(sub);
        if let Ok(rd) = fs::read_dir(&deps) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().map(|e| e == "rlib").unwrap_or(false) {
                    if let Ok(meta) = ent.metadata() {
                        found.push((p, meta.len(), meta.modified().unwrap_or(UNIX_EPOCH)));
                    }
                }
            }
        }
    }

    // Newest artifacts first (after toolchain binaries).
    found.sort_by(|a, b| b.2.cmp(&a.2));
    let mut selected = Vec::new();
    let mut total = 0u64;
    for (p, sz, _) in found {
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

fn gen_link_probe_rs() -> String {
    let mut s = String::from(
        "use std::collections::HashMap;\n\
         #[inline(never)] fn dead_unused_0(x: u64) -> u64 { x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(13) }\n\
         #[inline(never)] fn dead_unused_1(x: u64) -> u64 { dead_unused_0(x ^ 0xDEAD_BEEF) }\n",
    );
    for i in 0..64 {
        let _ = writeln!(
            s,
            "#[inline(never)] fn k_{i}(x: u64) -> String {{ let mut m = HashMap::new(); m.insert(x, format!(\"k_{i}_{{x}}\")); m.get(&x).cloned().unwrap_or_default() }}"
        );
    }
    s.push_str("fn main() { let mut acc = 0usize; ");
    for i in 0..64 {
        let _ = writeln!(s, "acc += k_{i}({i}).len();");
    }
    s.push_str("println!(\"{acc}\"); }\n");
    s
}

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
    #[cfg(target_feature = "bmi2")]
    unsafe {
        return core::arch::x86_64::_pdep_u64(x as u64, 0x5555_5555_5555_5555)
            | core::arch::x86_64::_pdep_u64(y as u64, 0xAAAA_AAAA_AAAA_AAAA);
    }
    #[cfg(not(target_feature = "bmi2"))]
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

fn count_disasm_insns(objdump: &Path, obj_path: &Path, label: &str) -> DisasmStats {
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
        st.total_insns += 1;
        if m.starts_with("vfmadd") || m.starts_with("vfnmadd") || m.starts_with("vfmsub") {
            st.fma_insns += 1;
        }
        if m.starts_with("vmov")
            || m.starts_with("vmul")
            || m.starts_with("vadd")
            || m.starts_with("vpxor")
        {
            st.avx_insns += 1;
        }
        if m.starts_with("pdep") || m.starts_with("pext") || m.starts_with("mulx") {
            st.bmi2_insns += 1;
        }
        if matches!(m.as_str(), "div" | "divb" | "divw" | "divl" | "divq" | "idiv" | "idivb" | "idivw" | "idivl" | "idivq") {
            st.div_insns += 1;
            if cur_fn.contains("rb_fastmod_kernel") {
                st.fastmod_div_insns += 1;
            } else if cur_fn.contains("rb_stdmod_kernel") {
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

/// Runs a real A/B link-time benchmark + `llvm-objdump` machine-code instruction audit.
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

    let probe_rs = dir.join("link_probe.rs");
    let exe_base = dir.join("probe_base.exe");
    let exe_lld = dir.join("probe_lld.exe");
    let dis_rs = dir.join("disasm_probe.rs");
    let obj_base = dir.join("dis_base.obj");
    let obj_tuned = dir.join("dis_tuned.obj");
    fs::write(&probe_rs, gen_link_probe_rs()).map_err(|e| format!("write link probe: {e}"))?;
    fs::write(&dis_rs, DISASM_PROBE_RS).map_err(|e| format!("write disasm probe: {e}"))?;

    let mut rep = RustBoostMeasureReport {
        host_triple: audit.host_triple.clone(),
        objdump_available: audit.llvm_objdump_available,
        ..Default::default()
    };

    // Baseline link (host default linker, multi-CU, warmed median of 3)
    let base_args = vec![
        "--edition=2021".to_string(),
        "--crate-type".to_string(),
        "bin".to_string(),
        "-C".to_string(),
        "codegen-units=16".to_string(),
        "-o".to_string(),
        exe_base.to_string_lossy().to_string(),
        probe_rs.to_string_lossy().to_string(),
    ];
    if let Some(ms) = measure_median_ms(&base_args, 3) {
        rep.baseline_link_ms = ms;
        rep.baseline_exe_bytes = fs::metadata(&exe_base).map(|m| m.len()).unwrap_or(0);
    }

    // LLD + GC link (multi-CU, warmed median of 3)
    if let Some((lld_path, host)) = resolve_active_rust_lld() {
        let flavor = if host.contains("windows-gnu") {
            "linker-flavor=gnu-lld"
        } else {
            "linker-flavor=lld-link"
        };
        let mut lld_args = vec![
            "--edition=2021".to_string(),
            "--crate-type".to_string(),
            "bin".to_string(),
            "-C".to_string(),
            "codegen-units=16".to_string(),
            "-C".to_string(),
            format!("linker={}", lld_path.to_string_lossy().replace('\\', "/")),
            "-C".to_string(),
            flavor.to_string(),
        ];
        if host.contains("windows-gnu") {
            lld_args.push("-C".to_string());
            lld_args.push("link-arg=-Wl,--gc-sections".to_string());
        } else {
            lld_args.push("-C".to_string());
            lld_args.push("link-arg=/OPT:REF".to_string());
            lld_args.push("-C".to_string());
            lld_args.push("link-arg=/OPT:ICF".to_string());
        }
        lld_args.push("-o".to_string());
        lld_args.push(exe_lld.to_string_lossy().to_string());
        lld_args.push(probe_rs.to_string_lossy().to_string());

        if let Some(ms) = measure_median_ms(&lld_args, 3) {
            rep.lld_available = true;
            rep.lld_link_ms = ms;
            rep.lld_exe_bytes = fs::metadata(&exe_lld).map(|m| m.len()).unwrap_or(0);
            if rep.baseline_link_ms > 0 {
                rep.link_speedup_x = (rep.baseline_link_ms as f64) / (rep.lld_link_ms as f64);
            }
        }
    }

    // Real llvm-objdump disassembly comparison (x86-64 baseline vs x86-64-v3 / host-tuned).
    if audit.llvm_objdump_available {
        let objdump = PathBuf::from(&audit.llvm_objdump_path);
        let tuned_cpu = if audit.isa_tier == "x86-64-v4" || audit.isa_tier == "x86-64-v3" {
            "x86-64-v3"
        } else {
            "native"
        };
        let b_obj_args = vec![
            "--edition=2021".to_string(),
            "--crate-type".to_string(),
            "lib".to_string(),
            "-C".to_string(),
            "opt-level=3".to_string(),
            "-C".to_string(),
            "target-cpu=x86-64".to_string(),
            "--emit=obj".to_string(),
            "-o".to_string(),
            obj_base.to_string_lossy().to_string(),
            dis_rs.to_string_lossy().to_string(),
        ];
        let t_obj_args = vec![
            "--edition=2021".to_string(),
            "--crate-type".to_string(),
            "lib".to_string(),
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
            rep.baseline_disasm = count_disasm_insns(&objdump, &obj_base, "x86-64");
        }
        if run_rustc_silent(&t_obj_args).is_some() {
            rep.tuned_disasm = count_disasm_insns(&objdump, &obj_tuned, tuned_cpu);
        }
    } else {
        rep.note = "llvm-objdump.exe not found (run: rustup component add llvm-tools)".to_string();
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(rep)
}

pub fn format_measure_report(r: &RustBoostMeasureReport) -> String {
    let mut s = String::with_capacity(512);
    let _ = writeln!(s, "=== RustBoost v{} A/B Link & Machine-Code Measure ===", RUST_BOOST_VERSION);
    let _ = writeln!(s, "Host triple      : {}", r.host_triple);
    if r.lld_available {
        let _ = writeln!(
            s,
            "Link time (64 fn): baseline={} ms ({} B) | rust-lld+GC={} ms ({} B) | speedup={:.2}x",
            r.baseline_link_ms,
            r.baseline_exe_bytes,
            r.lld_link_ms,
            r.lld_exe_bytes,
            r.link_speedup_x
        );
    } else {
        let _ = writeln!(
            s,
            "Link time (64 fn): baseline={} ms ({} B) | rust-lld=unavailable",
            r.baseline_link_ms, r.baseline_exe_bytes
        );
    }
    if r.objdump_available {
        let _ = writeln!(
            s,
            "Disasm [{}]  : insns={} | fma={} | avx={} | bmi2={} | div/idiv={} (fastmod_div={} vs stdmod_div={})",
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
            "Disasm [{}]: insns={} | fma={} | avx={} | bmi2={} | div/idiv={} (fastmod_div={} vs stdmod_div={})",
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
        let _ = writeln!(s, "Disasm           : {}", r.note);
    }
    s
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
}

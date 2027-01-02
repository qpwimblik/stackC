//! Offline Codebase Bug Hunt, Invariant Verification & Automated Fix Proposal Engine
//! (`DEEP_CALC_BUG_FIXES.txt`, format `DCBF1`) for `sc_top_runs_deep_calc` and `sc_top_runs`.
//!
//! Performs continuous offline scans across:
//! 1. Rust source modules (`src/*.rs`, `src/bin/*.rs`) for NaN-panic unwraps, unguarded
//!    transcendental domain calls, `todo!`/`unimplemented!` stubs, unguarded FFI/unsafe blocks,
//!    silent persistence error swallowing, and `FIXME`/`BUG:` markers (ignoring `#[cfg(test)]`).
//! 2. stackC scripts & libraries (`games/*.sc`, `examples/*.sc`, `stdlib/*.sc`) via parser,
//!    static verifier, and optimizer passes.
//! 3. Offline HTML monoliths and SAE/SAI asset bundles (`games/`, `examples/`) via `audit_html_file`
//!    and `sae::sc_sae_verify*`.
//! 4. Runtime numerical, 4D glome lighting, SWAR packing, and GPU T-spline shader parity invariants.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use stackc::blood_boost_core::is_blood_cpu_compatible;
use stackc::compiler_facade::altbt_swar::BalTrit64;
use stackc::compiler_facade::optimizer::optimize_program;
use stackc::compiler_facade::parser::{parse_library_or_unit_source, parse_source};
use stackc::compiler_facade::poly_swar::{
    poly4_cheb_dec16, poly4_cheb_enc16, poly4_snake_dec16, poly4_snake_enc16, poly_tower16_down,
    poly_tower16_up,
};
use stackc::compiler_facade::verifier::verify_program;
use stackc::deep_io::{
    append_progress_log_entry, collect_sorted_ext_files as collect_sorted_files,
    compute_workspace_fingerprint, now_secs, rust_raw_str_prefix,
    sanitize_slash as sanitize_field, write_atomic_str as write_atomic,
};
use stackc::engine_facade::ecstatica_engine::{CpuEcstaticaRenderer, ParallelPool, TileGrid};
use stackc::engine_facade::ecstatica_models::{ModelKind, ModelSceneState};
use stackc::engine_facade::hf_tspline_analytic::TSplineTileGrid;
use stackc::engine_facade::hf_tspline_gpu::{audit_tspline_gpu_shaders, TSplineGpuPackedTextures};
use stackc::engine_facade::hyperfocal::{hf_4d_glome_lift_f32, pn_pack_2to1, pn_unpack_2to1};
use stackc::hyper_unreal_path::{solve_hyperpath_plan, HYPER_UNREAL_PATH_H, HYPER_UNREAL_PATH_USH};
use stackc::hyperwin_math_compiler_opt::HostCpuIsaCaps;
use stackc::rust_boost_core::{base_gc_flags_for_host, lld_flavor_for_host};
use crate::msop_planner::{audit_html_file, extract_json_val_field};
use stackc::sae;

pub const BUG_FIXES_FILE: &str = "DEEP_CALC_BUG_FIXES.txt";
pub const MAX_STORED_BUGS: usize = 250;

#[derive(Clone, Debug)]
pub struct BugFinding {
    pub id: String,
    pub status: String,   // "OPEN" | "FIXED"
    pub severity: String, // "CRITICAL" | "HIGH" | "MEDIUM" | "LOW"
    pub category: String,
    pub file: String,
    pub line: usize,
    pub symptom: String,
    pub fix_proposal: String,
    pub verify_oracle: String,
    pub first_ts: u64,
    pub last_ts: u64,
    pub seen_count: usize,
}

#[derive(Clone, Debug)]
pub struct BugHuntState {
    pub version: usize,
    pub updated_ts: u64,
    pub ws_fp: String,
    pub scans_total: usize,
    pub files_scanned: usize,
    pub open_critical: usize,
    pub open_high: usize,
    pub open_medium: usize,
    pub open_low: usize,
    pub fixed_total: usize,
    pub findings: Vec<BugFinding>,
}

#[derive(Clone, Debug, Default)]
pub struct BugHuntSummary {
    pub exists: bool,
    pub scans_total: usize,
    pub files_scanned: usize,
    pub open_total: usize,
    pub open_critical: usize,
    pub open_high: usize,
    pub open_medium: usize,
    pub open_low: usize,
    pub fixed_total: usize,
    pub top_bug: String,
    pub ws_fp: String,
}

#[derive(Clone, Debug)]
pub struct BugUnitOutcome {
    pub score: f64,
    pub target: String,
    pub finding: String,
    pub action: String,
    pub oracle: String,
    pub new_open_bugs: usize,
    pub newly_fixed_bugs: usize,
}

#[derive(Clone, Debug)]
struct RawFinding {
    category: String,
    severity: String,
    file: String,
    line: usize,
    sig: String,
    symptom: String,
    fix_proposal: String,
    verify_oracle: String,
}

fn norm_rel_path(workspace: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(workspace).unwrap_or(path);
    rel.to_string_lossy().replace('\\', "/")
}

fn severity_rank(sev: &str) -> u8 {
    match sev {
        "CRITICAL" => 0,
        "HIGH" => 1,
        "MEDIUM" => 2,
        "LOW" => 3,
        _ => 4,
    }
}

fn recompute_counts(st: &mut BugHuntState) {
    let mut crit = 0usize;
    let mut high = 0usize;
    let mut med = 0usize;
    let mut low = 0usize;
    let mut fixed = 0usize;
    for f in &st.findings {
        if f.status == "OPEN" {
            match f.severity.as_str() {
                "CRITICAL" => crit += 1,
                "HIGH" => high += 1,
                "MEDIUM" => med += 1,
                "LOW" => low += 1,
                _ => {}
            }
        } else if f.status == "FIXED" {
            fixed += 1;
        }
    }
    st.open_critical = crit;
    st.open_high = high;
    st.open_medium = med;
    st.open_low = low;
    st.fixed_total = fixed;
}

fn sort_and_cap_findings(st: &mut BugHuntState) {
    st.findings.sort_by(|a, b| {
        let a_open = if a.status == "OPEN" { 0u8 } else { 1u8 };
        let b_open = if b.status == "OPEN" { 0u8 } else { 1u8 };
        a_open
            .cmp(&b_open)
            .then_with(|| severity_rank(&a.severity).cmp(&severity_rank(&b.severity)))
            .then_with(|| a.file.cmp(&b.file))
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.id.cmp(&b.id))
    });
    if st.findings.len() > MAX_STORED_BUGS {
        st.findings.truncate(MAX_STORED_BUGS);
    }
    recompute_counts(st);
}

fn make_bug_id(cat: &str, file: &str, sig: &str) -> String {
    let digest = sae::sc_sha256_str(&format!("{}|{}|{}", cat, file, sig));
    let cat_short: String = cat
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .take(12)
        .collect();
    let hex8: String = digest.chars().take(8).collect();
    format!("bug_{}_{}", cat_short, hex8)
}

pub fn load_bug_hunt_state(workspace: &Path) -> BugHuntState {
    let ws_fp = compute_workspace_fingerprint(workspace);
    let path = workspace.join(BUG_FIXES_FILE);
    let Ok(txt) = fs::read_to_string(&path) else {
        return BugHuntState {
            version: 1,
            updated_ts: 0,
            ws_fp,
            scans_total: 0,
            files_scanned: 0,
            open_critical: 0,
            open_high: 0,
            open_medium: 0,
            open_low: 0,
            fixed_total: 0,
            findings: Vec::new(),
        };
    };

    let mut version = 1usize;
    let mut updated_ts = 0u64;
    let mut parsed_fp = ws_fp.clone();
    let mut scans_total = 0usize;
    let mut files_scanned = 0usize;
    let mut findings = Vec::new();
    let mut saw_header = false;

    for line in txt.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("DCBF1|") {
            saw_header = true;
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "ver" => version = v.parse().unwrap_or(1),
                        "updated" => updated_ts = v.parse().unwrap_or(0),
                        "ws_fp" => parsed_fp = v.to_string(),
                        "scans" => scans_total = v.parse().unwrap_or(0),
                        "files" => files_scanned = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = t.strip_prefix("BUG|") {
            let p: Vec<&str> = rest.split('|').collect();
            if p.len() >= 12 {
                findings.push(BugFinding {
                    id: p[0].to_string(),
                    status: p[1].to_string(),
                    severity: p[2].to_string(),
                    category: p[3].to_string(),
                    file: p[4].to_string(),
                    line: p[5].parse().unwrap_or(0),
                    first_ts: p[6].parse().unwrap_or(0),
                    last_ts: p[7].parse().unwrap_or(0),
                    seen_count: p[8].parse().unwrap_or(1),
                    symptom: p[9].to_string(),
                    fix_proposal: p[10].to_string(),
                    verify_oracle: p[11..].join("/"),
                });
            }
        }
    }

    if !saw_header {
        return BugHuntState {
            version: 1,
            updated_ts: 0,
            ws_fp,
            scans_total: 0,
            files_scanned: 0,
            open_critical: 0,
            open_high: 0,
            open_medium: 0,
            open_low: 0,
            fixed_total: 0,
            findings: Vec::new(),
        };
    }

    let mut st = BugHuntState {
        version,
        updated_ts,
        ws_fp: parsed_fp,
        scans_total,
        files_scanned,
        open_critical: 0,
        open_high: 0,
        open_medium: 0,
        open_low: 0,
        fixed_total: 0,
        findings,
    };
    recompute_counts(&mut st);
    st
}

pub fn save_bug_hunt_state(workspace: &Path, st: &BugHuntState) -> Result<(), String> {
    let mut lines = Vec::with_capacity(st.findings.len() + 3);
    lines.push("# sc_top_runs_deep_calc automated codebase bug & fix proposal ledger".to_string());
    lines.push(format!(
        "DCBF1|ver={}|updated={}|ws_fp={}|scans={}|files={}|open_crit={}|open_high={}|open_med={}|open_low={}|fixed={}",
        st.version,
        st.updated_ts,
        sanitize_field(&st.ws_fp),
        st.scans_total,
        st.files_scanned,
        st.open_critical,
        st.open_high,
        st.open_medium,
        st.open_low,
        st.fixed_total
    ));
    for f in &st.findings {
        lines.push(format!(
            "BUG|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            sanitize_field(&f.id),
            sanitize_field(&f.status),
            sanitize_field(&f.severity),
            sanitize_field(&f.category),
            sanitize_field(&f.file),
            f.line,
            f.first_ts,
            f.last_ts,
            f.seen_count,
            sanitize_field(&f.symptom),
            sanitize_field(&f.fix_proposal),
            sanitize_field(&f.verify_oracle)
        ));
    }
    write_atomic(&workspace.join(BUG_FIXES_FILE), &(lines.join("\n") + "\n"))
}

pub fn format_bug_hunt_compact(st: &BugHuntState) -> String {
    let open_total = st.open_critical + st.open_high + st.open_medium + st.open_low;
    let top = st
        .findings
        .iter()
        .find(|f| f.status == "OPEN")
        .map(|f| format!("{}({}:{})", f.id, f.file, f.line))
        .unwrap_or_else(|| "none".to_string());
    format!(
        "open={}(C={}/H={}/M={}/L={})|fixed={}|files={}|scans={}|top={}",
        open_total,
        st.open_critical,
        st.open_high,
        st.open_medium,
        st.open_low,
        st.fixed_total,
        st.files_scanned,
        st.scans_total,
        top
    )
}

pub fn read_bug_hunt_summary(workspace: &Path) -> BugHuntSummary {
    let path = workspace.join(BUG_FIXES_FILE);
    if !path.is_file() {
        return BugHuntSummary::default();
    }
    let st = load_bug_hunt_state(workspace);
    let open_total = st.open_critical + st.open_high + st.open_medium + st.open_low;
    let top_bug = st
        .findings
        .iter()
        .find(|f| f.status == "OPEN")
        .map(|f| format!("[{}] {}:{} - {}", f.severity, f.file, f.line, f.symptom))
        .unwrap_or_else(|| "none".to_string());
    BugHuntSummary {
        exists: st.scans_total > 0 || !st.findings.is_empty(),
        scans_total: st.scans_total,
        files_scanned: st.files_scanned,
        open_total,
        open_critical: st.open_critical,
        open_high: st.open_high,
        open_medium: st.open_medium,
        open_low: st.open_low,
        fixed_total: st.fixed_total,
        top_bug,
        ws_fp: st.ws_fp,
    }
}

fn collect_rust_files(workspace: &Path) -> Vec<PathBuf> {
    stackc::deep_io::collect_rust_files(workspace)
}

fn collect_sc_files(workspace: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for d in ["games", "examples", "stdlib"] {
        out.extend(collect_sorted_files(&workspace.join(d), "sc"));
    }
    out.sort();
    out
}

fn collect_html_files(workspace: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for d in ["games", "examples"] {
        out.extend(collect_sorted_files(&workspace.join(d), "html"));
    }
    out.sort();
    out
}

fn collect_sae_files(workspace: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for d in ["games", "examples"] {
        out.extend(collect_sorted_files(&workspace.join(d), "sae"));
        out.extend(collect_sorted_files(&workspace.join(d), "sai"));
    }
    out.sort();
    out
}

fn count_braces_outside_strings(
    s: &str,
    in_block_comment: &mut bool,
    in_raw_hashes: &mut Option<usize>,
) -> (i32, i32, String, String) {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut opens = 0i32;
    let mut closes = 0i32;
    let mut code_only = String::with_capacity(s.len());
    let mut comment_only = String::new();

    while i < bytes.len() {
        if let Some(h) = *in_raw_hashes {
            if bytes[i] == b'"'
                && i + 1 + h <= bytes.len()
                && bytes[i + 1..i + 1 + h].iter().all(|&c| c == b'#')
            {
                *in_raw_hashes = None;
                code_only.push('"');
                i += 1 + h;
            } else {
                i += 1;
            }
            continue;
        }
        if *in_block_comment {
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                *in_block_comment = false;
                i += 2;
            } else {
                comment_only.push(bytes[i] as char);
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            *in_block_comment = true;
            i += 2;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            comment_only.push_str(&s[i..]);
            break;
        }
        if let Some((h, next_i)) = rust_raw_str_prefix(bytes, i) {
            *in_raw_hashes = Some(h);
            code_only.push('"');
            i = next_i;
            continue;
        }
        let b = bytes[i];
        if b == b'\'' {
            if i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'' {
                code_only.push_str(&s[i..i + 4]);
                i += 4;
                continue;
            }
            if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                code_only.push_str(&s[i..i + 3]);
                i += 3;
                continue;
            }
        }
        if b == b'"' {
            code_only.push('"');
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            code_only.push('"');
            continue;
        }
        if b == b'{' {
            opens += 1;
        } else if b == b'}' {
            closes += 1;
        }
        code_only.push(b as char);
        i += 1;
    }

    (opens, closes, code_only, comment_only)
}

fn scan_rust_file(workspace: &Path, abs_path: &Path) -> Vec<RawFinding> {
    let rel = norm_rel_path(workspace, abs_path);
    if rel == "src/deep_bug_hunt.rs" || rel.ends_with("/deep_bug_hunt.rs") {
        return Vec::new();
    }
    let Ok(txt) = fs::read_to_string(abs_path) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    let lines: Vec<&str> = txt.lines().collect();
    let mut in_block_comment = false;
    let mut in_raw_hashes: Option<usize> = None;
    let mut pending_cfg_test = false;
    let mut test_brace_depth = 0i32;
    let mut panic_hits_in_file = 0usize;
    let mut nan_hits_in_file = 0usize;
    let mut domain_hits_in_file = 0usize;
    let mut first_loadlib_line: Option<(usize, String)> = None;
    let mut has_dll_lifecycle = false;

    for (idx, raw_line) in lines.iter().enumerate() {
        let lineno = idx + 1;
        let (opens, closes, code, comment) =
            count_braces_outside_strings(raw_line, &mut in_block_comment, &mut in_raw_hashes);
        let trimmed = code.trim();

        if test_brace_depth > 0 {
            test_brace_depth += opens - closes;
            if test_brace_depth < 0 {
                test_brace_depth = 0;
            }
            continue;
        }
        if trimmed.contains("#[cfg(test)]") {
            if opens > closes {
                test_brace_depth = opens - closes;
            } else {
                pending_cfg_test = true;
            }
            continue;
        }
        if pending_cfg_test {
            if opens > closes {
                test_brace_depth = opens - closes;
                pending_cfg_test = false;
                continue;
            } else if opens > 0 || trimmed.ends_with(';') {
                pending_cfg_test = false;
                continue;
            }
        }

        // Check marker comments (`FIXME` / `BUG:` / `XXX`)
        if !comment.is_empty() {
            let cu = comment.to_ascii_uppercase();
            if cu.contains("FIXME") || cu.contains("BUG:") || cu.contains("XXX") {
                out.push(RawFinding {
                    category: "rust_marker_bug".into(),
                    severity: "MEDIUM".into(),
                    file: rel.clone(),
                    line: lineno,
                    sig: format!("marker:{}", comment.trim().chars().take(48).collect::<String>()),
                    symptom: format!("Developer bug marker: {}", comment.trim()),
                    fix_proposal: "Resolve marked FIXME/BUG item and add a regression test".into(),
                    verify_oracle: "cargo test --release".into(),
                });
            }
        }

        if code.is_empty() {
            continue;
        }

        if first_loadlib_line.is_none()
            && (code.contains("LoadLibraryA(") || code.contains("LoadLibraryW("))
            && !code.contains("fn LoadLibrary")
        {
            first_loadlib_line = Some((lineno, trimmed.chars().take(64).collect()));
        }
        if !has_dll_lifecycle
            && (code.contains("FreeLibrary")
                || code.contains("OnceLock")
                || code.contains("Once::")
                || code.contains("AtomicUsize")
                || code.contains("AtomicPtr"))
        {
            has_dll_lifecycle = true;
        }

        if code.contains("partial_cmp(") && (code.contains(".unwrap()") || code.contains(".expect(")) {
            if nan_hits_in_file < 4 {
                nan_hits_in_file += 1;
                out.push(RawFinding {
                    category: "rust_nan_panic".into(),
                    severity: "HIGH".into(),
                    file: rel.clone(),
                    line: lineno,
                    sig: trimmed.chars().take(64).collect(),
                    symptom: format!("NaN panic risk in partial_cmp unwrap: `{}`", trimmed),
                    fix_proposal: "Replace `.partial_cmp(...).unwrap()` with `.unwrap_or(std::cmp::Ordering::Equal)` or `.total_cmp(...)`".into(),
                    verify_oracle: "cargo test --release".into(),
                });
            }
        }

        if code.contains("todo!(") || code.contains("unimplemented!(") {
            out.push(RawFinding {
                category: "rust_todo_stub".into(),
                severity: "HIGH".into(),
                file: rel.clone(),
                line: lineno,
                sig: trimmed.chars().take(64).collect(),
                symptom: format!("Runtime panic stub in production code: `{}`", trimmed),
                fix_proposal: "Implement missing branch or return explicit Err(...) instead of panicking".into(),
                verify_oracle: "cargo test --release".into(),
            });
        }

        let is_lock_poison = code.contains(".lock().unwrap()")
            || code.contains(".lock().expect(")
            || code.contains(".read().unwrap()")
            || code.contains(".write().unwrap()")
            || code.contains(".read().expect(")
            || code.contains(".write().expect(");
        let is_expect_panic = code.contains(".expect(") && !code.contains("self.expect(");
        if (is_lock_poison || code.contains(".unwrap()") || is_expect_panic)
            && !code.contains("partial_cmp(")
            && !trimmed.starts_with("assert")
        {
            if panic_hits_in_file < 3 {
                panic_hits_in_file += 1;
                let (sev, fix) = if is_lock_poison {
                    (
                        "MEDIUM",
                        "Use `.lock()/.read()/.write().unwrap_or_else(|e| e.into_inner())` or handle LockResult cleanly",
                    )
                } else if is_expect_panic {
                    (
                        "LOW",
                        "Replace `.expect(...)` with `?`, `let ... else`, or explicit `Err(...)` to prevent panic",
                    )
                } else {
                    (
                        "LOW",
                        "Replace `.unwrap()` with `?`, `let ... else`, or `.unwrap_or_default()` to prevent panic",
                    )
                };
                let symptom = if is_expect_panic && !code.contains(".unwrap()") {
                    format!("Unchecked expect in runtime path: `{}`", trimmed)
                } else {
                    format!("Unchecked unwrap in runtime path: `{}`", trimmed)
                };
                out.push(RawFinding {
                    category: "rust_panic_risk".into(),
                    severity: sev.into(),
                    file: rel.clone(),
                    line: lineno,
                    sig: trimmed.chars().take(64).collect(),
                    symptom,
                    fix_proposal: fix.into(),
                    verify_oracle: "cargo test --release".into(),
                });
            }
        }

        if (code.contains(".atanh(") || code.contains(".asin(") || code.contains(".acos("))
            && !code.contains(".clamp(")
            && !code.contains(".min(")
            && !code.contains(".max(")
            && !code.contains(".contains(")
        {
            if domain_hits_in_file < 3 {
                domain_hits_in_file += 1;
                out.push(RawFinding {
                    category: "rust_domain_nan".into(),
                    severity: "MEDIUM".into(),
                    file: rel.clone(),
                    line: lineno,
                    sig: trimmed.chars().take(64).collect(),
                    symptom: format!("Inverse trig/hyperbolic call without inline domain clamp: `{}`", trimmed),
                    fix_proposal: "Clamp input to `(-0.999999, 0.999999)` before `.atanh`/`.asin`/`.acos` to avoid NaN".into(),
                    verify_oracle: "U:sweep(hyperfocal)".into(),
                });
            }
        }

        let is_cuda_default_stream = (code.contains("cu_stream_create(")
            || code.contains("f_stream_create(")
            || code.contains("cu_st_new(")
            || code.contains("cuStreamCreate(")
            || code.contains("c_sc(&mut stream"))
            && code.contains(", 0)");
        let is_cuda_global_cap = (code.contains("cu_begin_cap(")
            || code.contains("cuStreamBeginCapture")
            || code.contains("f_beg(stream")
            || code.contains("bc(self.stream, 0)"))
            && code.contains(", 0)");
        if is_cuda_default_stream || is_cuda_global_cap {
            let fix = if is_cuda_global_cap {
                "Use CU_STREAM_CAPTURE_MODE_THREAD_LOCAL (1) instead of GLOBAL (0) in stream capture"
            } else {
                "Use CU_STREAM_NON_BLOCKING (1) instead of DEFAULT (0) when creating CUDA streams"
            };
            out.push(RawFinding {
                category: "cuda_stream_concurrency".into(),
                severity: "HIGH".into(),
                file: rel.clone(),
                line: lineno,
                sig: trimmed.chars().take(64).collect(),
                symptom: format!("CUDA stream concurrency hazard: `{}`", trimmed),
                fix_proposal: fix.into(),
                verify_oracle: "cargo test -p stackc --lib -- --test-threads=4".into(),
            });
        }

        if (code.contains("std::mem::transmute")
            || code.contains("core::mem::transmute")
            || code.contains("from_raw_parts")
            || code.contains("copy_nonoverlapping("))
            && !raw_line.to_ascii_uppercase().contains("SAFETY")
        {
            let start = idx.saturating_sub(5);
            let near_has_safety = lines[start..=idx]
                .iter()
                .any(|l| l.to_ascii_uppercase().contains("SAFETY"));
            if !near_has_safety {
                out.push(RawFinding {
                    category: "rust_unsafe_ffi".into(),
                    severity: "MEDIUM".into(),
                    file: rel.clone(),
                    line: lineno,
                    sig: trimmed.chars().take(64).collect(),
                    symptom: format!("Unsafe pointer/transmute without adjacent SAFETY invariant: `{}`", trimmed),
                    fix_proposal: "Audit alignment/length/lifetime invariant and document `// SAFETY:` or use safe conversion".into(),
                    verify_oracle: "cargo test --release".into(),
                });
            }
        }

        if code.contains("let _ = fs::write(")
            || code.contains("let _ = std::fs::write(")
            || code.contains("let _ = fs::rename(")
            || code.contains("let _ = std::fs::rename(")
        {
            out.push(RawFinding {
                category: "rust_error_swallow".into(),
                severity: "LOW".into(),
                file: rel.clone(),
                line: lineno,
                sig: trimmed.chars().take(64).collect(),
                symptom: format!("Silent persistence error discarded: `{}`", trimmed),
                fix_proposal: "Return Result or log persistence failure instead of `let _ = fs::write/rename(...)`".into(),
                verify_oracle: "cargo test --release".into(),
            });
        }
    }

    if let Some((ll_line, ll_snip)) = first_loadlib_line {
        if !has_dll_lifecycle {
            out.push(RawFinding {
                category: "win32_dll_leak".into(),
                severity: "HIGH".into(),
                file: rel.clone(),
                line: ll_line,
                sig: ll_snip.clone(),
                symptom: format!("LoadLibrary call without FreeLibrary or OnceLock/static caching: `{}`", ll_snip),
                fix_proposal: "Cache the HMODULE in a `OnceLock` or pair with `FreeLibrary` on all return paths".into(),
                verify_oracle: "cargo test --release".into(),
            });
        }
    }

    out
}

fn scan_sc_file(workspace: &Path, abs_path: &Path) -> Vec<RawFinding> {
    let rel = norm_rel_path(workspace, abs_path);
    if rel.contains("errors_demo") || rel.contains("error_demo") {
        return Vec::new();
    }
    let Ok(src) = fs::read_to_string(abs_path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let is_stdlib = rel.starts_with("stdlib/") || src.trim_start().starts_with("library ");

    if is_stdlib {
        let mod_name = abs_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("stdlib");
        if let Err(e) = parse_library_or_unit_source(&src, mod_name) {
            out.push(RawFinding {
                category: "sc_parse_verify".into(),
                severity: "HIGH".into(),
                file: rel.clone(),
                line: e.line,
                sig: format!("lib_parse:{}", e.message.chars().take(48).collect::<String>()),
                symptom: format!("Library parse error at line {}: {}", e.line, e.message),
                fix_proposal: "Fix stackC library syntax/token mismatch at reported line".into(),
                verify_oracle: format!("V:{}", rel),
            });
        }
        return out;
    }

    match parse_source(&src) {
        Err(e) => {
            out.push(RawFinding {
                category: "sc_parse_verify".into(),
                severity: "CRITICAL".into(),
                file: rel.clone(),
                line: e.line,
                sig: format!("parse:{}", e.message.chars().take(48).collect::<String>()),
                symptom: format!("stackC parse error at line {}: {}", e.line, e.message),
                fix_proposal: "Fix stackC syntax error at reported line and re-verify".into(),
                verify_oracle: format!("V:{}", rel),
            });
        }
        Ok(prog) => {
            let report = verify_program(&prog, abs_path.parent());
            for d in &report.diagnostics {
                let sev = if d.lvl == "err" { "CRITICAL" } else { "MEDIUM" };
                let fix = d
                    .fix
                    .clone()
                    .unwrap_or_else(|| format!("Resolve {} diagnostic `{}` in {}", d.code, d.sym, rel));
                out.push(RawFinding {
                    category: "sc_parse_verify".into(),
                    severity: sev.into(),
                    file: rel.clone(),
                    line: d.ln,
                    sig: format!("{}:{}:{}", d.code, d.sym, d.ln),
                    symptom: format!("[{}] {} ({}): {}", d.code, d.sym, d.lvl, d.msg),
                    fix_proposal: fix,
                    verify_oracle: format!("V:{}", rel),
                });
            }
            let _ = optimize_program(&prog);
        }
    }

    out
}

fn scan_html_file(workspace: &Path, abs_path: &Path) -> Vec<RawFinding> {
    let rel = norm_rel_path(workspace, abs_path);
    let mut out = Vec::new();
    match audit_html_file(abs_path) {
        Ok(aud) => {
            if !aud.syntax {
                out.push(RawFinding {
                    category: "html_audit".into(),
                    severity: "CRITICAL".into(),
                    file: rel.clone(),
                    line: 1,
                    sig: "html_syntax".into(),
                    symptom: format!("HTML/JS syntax check failed on {} (notes={})", aud.fname, aud.notes),
                    fix_proposal: format!("Fix script/HTML structural error ({}) in {}", aud.notes, rel),
                    verify_oracle: format!("Y:html_audit({})", aud.fname),
                });
            } else if !aud.offline {
                out.push(RawFinding {
                    category: "html_audit".into(),
                    severity: "HIGH".into(),
                    file: rel.clone(),
                    line: 1,
                    sig: "html_offline".into(),
                    symptom: format!("HTML monolith violates offline rule (notes={})", aud.notes),
                    fix_proposal: "Inline external CDN/network references for 100% offline self-containment".into(),
                    verify_oracle: format!("Y:html_audit({})", aud.fname),
                });
            } else if aud.score < 95 {
                out.push(RawFinding {
                    category: "html_audit".into(),
                    severity: "MEDIUM".into(),
                    file: rel.clone(),
                    line: 1,
                    sig: format!("html_score_{}", aud.score),
                    symptom: format!("HTML audit score {}/100 ({})", aud.score, aud.notes),
                    fix_proposal: format!("Address audit notes `{}` in {}", aud.notes, rel),
                    verify_oracle: format!("Y:html_audit({})", aud.fname),
                });
            }
        }
        Err(e) => {
            out.push(RawFinding {
                category: "html_audit".into(),
                severity: "HIGH".into(),
                file: rel,
                line: 1,
                sig: "html_read_err".into(),
                symptom: format!("Failed HTML audit: {}", e),
                fix_proposal: "Ensure valid UTF-8 HTML file on disk".into(),
                verify_oracle: "Y:html_audit(all)".into(),
            });
        }
    }
    out
}

fn scan_sae_file(workspace: &Path, abs_path: &Path) -> Vec<RawFinding> {
    let rel = norm_rel_path(workspace, abs_path);
    let p_str = abs_path.to_string_lossy().to_string();
    let is_sai = abs_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|e| e.eq_ignore_ascii_case("sai"))
        .unwrap_or(false);
    let mut out = Vec::new();
    let (info, ok_verify) = if is_sai {
        (sae::sc_sae_inspect_sai(&p_str), sae::sc_sae_verify_sai(&p_str))
    } else {
        (sae::sc_sae_inspect(&p_str), sae::sc_sae_verify(&p_str))
    };
    let valid = ok_verify && info.contains("\"valid\":true");
    if !valid {
        out.push(RawFinding {
            category: "sae_bundle".into(),
            severity: "CRITICAL".into(),
            file: rel,
            line: 1,
            sig: "sae_invalid".into(),
            symptom: format!("Corrupt or checksum-mismatch SAE/SAI bundle: {}", info),
            fix_proposal: "Repack SAE/SAI bundle with valid SHA-256 manifest via A:repack or pack_sae_games".into(),
            verify_oracle: "A:audit(all)".into(),
        });
    } else if !is_sai && extract_json_val_field(&info, "has_rans") != "true" {
        out.push(RawFinding {
            category: "sae_bundle".into(),
            severity: "LOW".into(),
            file: rel,
            line: 1,
            sig: "sae_no_rans".into(),
            symptom: "SAE/SAI bundle lacks SAE_FLAG_RANS compression".into(),
            fix_proposal: "Repack bundle with rANS delta entropy enabled to cut footprint".into(),
            verify_oracle: "U:sweep(sae)".into(),
        });
    }
    out
}

fn run_runtime_invariant_probes(pool: &ParallelPool) -> Vec<RawFinding> {
    let mut out = Vec::new();

    // 1. GPU shader invariant audit
    if let Err(e) = audit_tspline_gpu_shaders() {
        out.push(RawFinding {
            category: "gpu_shader_parity".into(),
            severity: "CRITICAL".into(),
            file: "src/hf_tspline_gpu.rs".into(),
            line: 597,
            sig: "shader_audit_fail".into(),
            symptom: format!("T-spline GPU shader audit failed: {}", e),
            fix_proposal: "Restore #version 330 core / glome lift shaders without raymarch or triangle bodies".into(),
            verify_oracle: "cargo test --release tspline".into(),
        });
    }

    // 2. Model scene -> GPU packed texture parity + headless CPU render sanity
    let mut mst = ModelSceneState::new(0, 0);
    mst.switch_model(ModelKind::from_index(0));
    mst.step(0.016);
    let cam = mst.camera_frame(64, 36);
    let mut tgrid = TSplineTileGrid::new(64, 36);
    tgrid.bin_tsplines(&cam, &mst.tsplines, 1.0, 1.0);
    let mut packed = TSplineGpuPackedTextures::new();
    packed.pack(&mst.tsplines, &tgrid);
    let (mismatches, max_err) = packed.verify_parity(&mst.tsplines, &tgrid);
    if mismatches > 0 || !max_err.is_finite() || max_err > 1e-4 {
        out.push(RawFinding {
            category: "gpu_shader_parity".into(),
            severity: "HIGH".into(),
            file: "src/hf_tspline_gpu.rs".into(),
            line: 267,
            sig: "gpu_pack_parity".into(),
            symptom: format!(
                "TSpline GPU packed texture parity mismatch: mismatches={} max_err={:.3e}",
                mismatches, max_err
            ),
            fix_proposal: "Align TSplineGpuPackedTextures::pack texel layout with verify_parity and unpackTSplinePatch".into(),
            verify_oracle: "cargo test --release tspline".into(),
        });
    }

    let mut rend = CpuEcstaticaRenderer::new(64, 36);
    let mut grid = TileGrid::new(64, 36);
    let rp = mst.render_params(&cam);
    grid.set_volumes(&mst.plumes, &mst.motes);
    let st = rend.render_parallel_with_tsplines(
        pool,
        &cam,
        &mst.tsplines,
        &mst.track,
        &mut grid,
        &rp,
        &mst.lanterns,
        None,
    );
    if !st.total_ms.is_finite() || !st.max_tile_ms.is_finite() || rend.rgba8.len() != 64 * 36 * 4 {
        out.push(RawFinding {
            category: "runtime_invariant".into(),
            severity: "CRITICAL".into(),
            file: "src/ecstatica_engine.rs".into(),
            line: 9138,
            sig: "cpu_render_stats".into(),
            symptom: format!(
                "CpuEcstaticaRenderer produced non-finite timings or wrong buffer size (total_ms={})",
                st.total_ms
            ),
            fix_proposal: "Guard NaN tile bounds/frame buffer resize in render_parallel_with_tsplines".into(),
            verify_oracle: "Y:ecstatica(models_profile)".into(),
        });
    }

    // 3. 4D Glome S^3 unit norm invariant
    for p in [[0.0_f32, 0.0, 0.0], [1.0e3, -1.0e3, 1.0e3]] {
        let g = hf_4d_glome_lift_f32(p, [0.0, 0.0, 0.0], 1.25);
        let norm2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + g[3] * g[3];
        if !norm2.is_finite() || (norm2 - 1.0).abs() > 1e-3 {
            out.push(RawFinding {
                category: "runtime_invariant".into(),
                severity: "CRITICAL".into(),
                file: "src/hyperfocal.rs".into(),
                line: 2999,
                sig: "glome_s3_norm".into(),
                symptom: format!("hf_4d_glome_lift_f32 departed S^3 unit sphere: norm2={:.5}", norm2),
                fix_proposal: "Verify stereographic denominator clamping in hf_4d_glome_lift_f32".into(),
                verify_oracle: "U:sweep(hyperfocal)".into(),
            });
            break;
        }
    }

    // 4. Poly-numeral SWAR packing & hyperfocal bridge invariant
    let pk = pn_pack_2to1(6, 0.37, 0.64, 0.0, 1.0, 0.0, 1.0, 128);
    let (ar, br, _, _) = pn_unpack_2to1(6, pk, 0.0, 1.0, 0.0, 1.0, 128);
    let swar_err = (ar - 0.37).hypot(br - 0.64);
    let pkt = sae::sc_hyp_eval("bridge(dim=4;kappa=-1.0;focus=1.5)");
    if !swar_err.is_finite() || swar_err > 0.03 || sae::sc_hyp_get(&pkt, "ok") != "true" {
        out.push(RawFinding {
            category: "runtime_invariant".into(),
            severity: "HIGH".into(),
            file: "src/hyperfocal.rs".into(),
            line: 1,
            sig: "swar_bridge_invariant".into(),
            symptom: format!("SWAR packing or hyperfocal bridge invariant failure (err={:.4})", swar_err),
            fix_proposal: "Verify pn_pack_2to1 quantization bins and bridge dim range".into(),
            verify_oracle: "U:sweep(hyperfocal);; Y:poly4_opt".into(),
        });
    }

    // 5. Poly-SWAR bijection invariant
    let poly_ok = [0u64, u64::MAX, 0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210]
        .iter()
        .all(|&w| poly4_snake_dec16(poly4_snake_enc16(w)) == w && poly4_cheb_dec16(poly4_cheb_enc16(w)) == w)
        && [0u16, u16::MAX, 0x5A3C, 0xA5C3]
            .iter()
            .all(|&v| poly_tower16_up(poly_tower16_down(v)) == v);
    if !poly_ok {
        out.push(RawFinding {
            category: "runtime_invariant".into(),
            severity: "CRITICAL".into(),
            file: "src/poly_swar.rs".into(),
            line: 1,
            sig: "poly_swar_bijection".into(),
            symptom: "Poly-SWAR enc/dec bijection identity failed".into(),
            fix_proposal: "Verify poly4_snake/poly4_cheb/poly_tower16 inverse bit masks".into(),
            verify_oracle: "cargo test -p stackc --lib poly_swar".into(),
        });
    }

    // 6. BalTrit64 dead-zone algebra invariant
    let mut vals = [0.0f32; 64];
    for (i, slot) in vals.iter_mut().enumerate() {
        *slot = if i < 16 { 1.0 } else if i < 32 { -1.0 } else { 0.0 };
    }
    let bt = BalTrit64::from_f32_deadzone(&vals, 0.25);
    if bt.pos != 0xFFFF || bt.neg != 0xFFFF_0000 || bt.dot_i32(bt) != 32 {
        out.push(RawFinding {
            category: "runtime_invariant".into(),
            severity: "CRITICAL".into(),
            file: "src/altbt_swar.rs".into(),
            line: 220,
            sig: "baltrit64_algebra".into(),
            symptom: format!("BalTrit64 identity failed: pos=0x{:x} neg=0x{:x} dot={}", bt.pos, bt.neg, bt.dot_i32(bt)),
            fix_proposal: "Check BalTrit64::from_f32_deadzone and dot_i32 bit masks".into(),
            verify_oracle: "cargo test -p stackc --lib altbt_swar".into(),
        });
    }

    // 7. BloodBooster BLOOD_CPU SIGILL guard invariant
    let isa_v3 = HostCpuIsaCaps {
        avx2: true, fma: true, bmi2: true, popcnt: true, ..HostCpuIsaCaps::default()
    };
    if is_blood_cpu_compatible("x86-64-v4", &isa_v3, false)
        || !is_blood_cpu_compatible("x86-64-v3", &isa_v3, false)
    {
        out.push(RawFinding {
            category: "runtime_invariant".into(),
            severity: "HIGH".into(),
            file: "src/blood_boost_core.rs".into(),
            line: 438,
            sig: "blood_cpu_sigill_guard".into(),
            symptom: "is_blood_cpu_compatible misclassified x86-64-v3/v4 host safety".into(),
            fix_proposal: "Check AVX-512/AVX2 feature gating in is_blood_cpu_compatible".into(),
            verify_oracle: "cargo test -p stackc --lib blood_boost".into(),
        });
    }

    // 8. HyperUnreal v4.0.0 HyperPath Pareto solver & SM6 shader/header invariants
    let hp = solve_hyperpath_plan("balanced", Some(false));
    let hp_ok = hp.pareto_score.is_finite()
        && hp.pareto_score > 0.0
        && (25..=100).contains(&hp.internal_scale_pct)
        && hp.pyramid_levels >= 3
        && HYPER_UNREAL_PATH_USH.contains("HuRayBoundingConeReject")
        && HYPER_UNREAL_PATH_USH.contains("HuDisentangledReflFlowCS")
        && HYPER_UNREAL_PATH_USH.contains("HuHyperTsr6ResolveCS")
        && HYPER_UNREAL_PATH_USH.contains("HuReservoirGI")
        && HYPER_UNREAL_PATH_USH.contains("HuKullaContyGgxMultiScatter")
        && HYPER_UNREAL_PATH_H.contains("HyperPathBudgetGovernor");
    if !hp_ok {
        out.push(RawFinding {
            category: "runtime_invariant".into(),
            severity: "HIGH".into(),
            file: "src/hyper_unreal_path.rs".into(),
            line: 45,
            sig: "hyper_path_invariants".into(),
            symptom: format!(
                "HyperPath invariant failure: pareto={:.3} scale={} pyramid={}",
                hp.pareto_score, hp.internal_scale_pct, hp.pyramid_levels
            ),
            fix_proposal: "Verify solve_hyperpath_plan and HYPER_UNREAL_PATH_USH/_H required symbols".into(),
            verify_oracle: "cargo test -p stackc --lib hyper_unreal_path".into(),
        });
    }

    // 9. RustBoost cross-platform LLD flavor & linker GC flag invariants
    let rb_ok = lld_flavor_for_host("x86_64-pc-windows-msvc") == "linker-flavor=lld-link"
        && lld_flavor_for_host("aarch64-apple-darwin") == "linker-flavor=ld64.lld"
        && lld_flavor_for_host("x86_64-unknown-linux-gnu") == "linker-flavor=gnu-lld"
        && base_gc_flags_for_host("x86_64-pc-windows-msvc")
            .iter()
            .any(|f| f.contains("/OPT:REF"))
        && base_gc_flags_for_host("x86_64-unknown-linux-gnu")
            .iter()
            .any(|f| f.contains("--gc-sections"))
        && base_gc_flags_for_host("aarch64-apple-darwin")
            .iter()
            .any(|f| f.contains("-dead_strip"));
    if !rb_ok {
        out.push(RawFinding {
            category: "runtime_invariant".into(),
            severity: "HIGH".into(),
            file: "src/rust_boost_core.rs".into(),
            line: 1159,
            sig: "rust_boost_host_invariants".into(),
            symptom: "RustBoost LLD flavor or dead-code GC linker flags mismatched host triple".into(),
            fix_proposal: "Check lld_flavor_for_host and base_gc_flags_for_host triple matching".into(),
            verify_oracle: "cargo test -p stackc --lib rust_boost".into(),
        });
    }

    // Phase 3: LHL differential fuzzing across stackC VM/optimizer, E-Graph certification, and SAT portfolio
    let fz = crate::deep_fuzz_opt::run_lhl_differential_fuzz_suite(8, 8, 4);
    for d in fz.discrepancies {
        out.push(RawFinding {
            category: "lhl_diff_fuzz".into(),
            severity: "CRITICAL".into(),
            file: "__runtime_invariants__".into(),
            line: d.case_idx + 1,
            sig: format!("fuzz_{}_{}", d.oracle, d.case_idx),
            symptom: format!(
                "{} [seed={}]: {}",
                d.symptom,
                d.seed_hex.get(..12).unwrap_or(d.seed_hex.as_str()),
                d.snippet.chars().take(120).collect::<String>()
            ),
            fix_proposal: format!(
                "Replay with DeepEntropyStream::from_seed_hex(\"{}\", \"deep_bug_hunt_fuzz\") to bisect {}",
                d.seed_hex, d.oracle
            ),
            verify_oracle: "U:deep(bug_hunt)".into(),
        });
    }

    out
}

fn reconcile_findings(
    prev: &[BugFinding],
    observed: Vec<RawFinding>,
    now: u64,
    scope_file_filter: Option<&str>,
) -> (Vec<BugFinding>, usize, usize) {
    let mut by_id: BTreeMap<String, BugFinding> = BTreeMap::new();
    for f in prev {
        by_id.insert(f.id.clone(), f.clone());
    }

    let mut seen_ids = HashSet::new();
    let mut new_open = 0usize;

    for raw in observed {
        let id = make_bug_id(&raw.category, &raw.file, &raw.sig);
        seen_ids.insert(id.clone());
        match by_id.get_mut(&id) {
            Some(ex) => {
                if ex.status != "OPEN" {
                    new_open += 1;
                }
                ex.status = "OPEN".to_string();
                ex.severity = raw.severity;
                ex.category = raw.category;
                ex.file = raw.file;
                ex.line = raw.line;
                ex.symptom = sanitize_field(&raw.symptom);
                ex.fix_proposal = sanitize_field(&raw.fix_proposal);
                ex.verify_oracle = sanitize_field(&raw.verify_oracle);
                ex.last_ts = now;
                ex.seen_count = ex.seen_count.saturating_add(1);
            }
            None => {
                new_open += 1;
                by_id.insert(
                    id.clone(),
                    BugFinding {
                        id,
                        status: "OPEN".to_string(),
                        severity: raw.severity,
                        category: raw.category,
                        file: raw.file,
                        line: raw.line,
                        symptom: sanitize_field(&raw.symptom),
                        fix_proposal: sanitize_field(&raw.fix_proposal),
                        verify_oracle: sanitize_field(&raw.verify_oracle),
                        first_ts: now,
                        last_ts: now,
                        seen_count: 1,
                    },
                );
            }
        }
    }

    let mut newly_fixed = 0usize;
    for (id, f) in by_id.iter_mut() {
        if f.status == "OPEN" && !seen_ids.contains(id) {
            let in_scope = match scope_file_filter {
                Some("__runtime_invariants__") => {
                    f.category == "runtime_invariant" || f.category == "gpu_shader_parity"
                }
                Some(rel) => f.file == rel,
                None => true,
            };
            if in_scope {
                f.status = "FIXED".to_string();
                f.last_ts = now;
                newly_fixed += 1;
            }
        }
    }

    (by_id.into_values().collect(), new_open, newly_fixed)
}

/// Runs an offline codebase bug hunt and writes `DEEP_CALC_BUG_FIXES.txt`.
/// Returns `(updated_state, new_open_count, newly_fixed_count)`.
pub fn run_codebase_bug_hunt(
    workspace: &Path,
    pool: &ParallelPool,
    force_full: bool,
) -> Result<(BugHuntState, usize, usize), String> {
    let mut st = load_bug_hunt_state(workspace);
    let ws_fp = compute_workspace_fingerprint(workspace);
    let now = now_secs();

    let need_full = force_full || st.scans_total == 0 || st.ws_fp != ws_fp;
    if !need_full {
        let rt_obs = run_runtime_invariant_probes(pool);
        let (merged, new_open, newly_fixed) =
            reconcile_findings(&st.findings, rt_obs, now, Some("__runtime_invariants__"));
        st.findings = merged;
        st.scans_total += 1;
        st.updated_ts = now;
        st.ws_fp = ws_fp;
        sort_and_cap_findings(&mut st);
        save_bug_hunt_state(workspace, &st)?;
        return Ok((st, new_open, newly_fixed));
    }

    let mut observed = Vec::new();
    let rs_files = collect_rust_files(workspace);
    let sc_files = collect_sc_files(workspace);
    let html_files = collect_html_files(workspace);
    let sae_files = collect_sae_files(workspace);

    for p in &rs_files {
        observed.extend(scan_rust_file(workspace, p));
    }
    for p in &sc_files {
        observed.extend(scan_sc_file(workspace, p));
    }
    for p in &html_files {
        observed.extend(scan_html_file(workspace, p));
    }
    for p in &sae_files {
        observed.extend(scan_sae_file(workspace, p));
    }
    observed.extend(run_runtime_invariant_probes(pool));

    let total_files = rs_files.len() + sc_files.len() + html_files.len() + sae_files.len();
    let (merged, new_open, newly_fixed) = reconcile_findings(&st.findings, observed, now, None);

    let new_crit_high = merged
        .iter()
        .filter(|f| {
            f.status == "OPEN"
                && f.first_ts == now
                && (f.severity == "CRITICAL" || f.severity == "HIGH")
        })
        .count();

    st.findings = merged;
    st.scans_total += 1;
    st.files_scanned = total_files;
    st.updated_ts = now;
    st.ws_fp = ws_fp;
    sort_and_cap_findings(&mut st);
    save_bug_hunt_state(workspace, &st)?;

    if new_crit_high > 0 || newly_fixed > 0 {
        let note = format!(
            "bug_hunt_full|files={}|open_crit={}|open_high={}|new_crit_high={}|fixed_now={}",
            total_files, st.open_critical, st.open_high, new_crit_high, newly_fixed
        );
        let _ = append_progress_log_entry(workspace, "sc_top_runs_deep_calc", "BUG_HUNT", &note);
    }

    Ok((st, new_open, newly_fixed))
}

/// Incremental single-target evaluator used by multi-week mission `opt_codebase_bug_hunt`.
pub fn eval_bug_hunt_unit(
    workspace: &Path,
    pool: &ParallelPool,
    unit_idx: usize,
) -> BugUnitOutcome {
    #[derive(Clone)]
    enum Target {
        Rust(PathBuf),
        Sc(PathBuf),
        Html(PathBuf),
        Sae(PathBuf),
        Runtime,
    }

    let mut targets = Vec::new();
    for p in collect_rust_files(workspace) {
        targets.push(Target::Rust(p));
    }
    for p in collect_sc_files(workspace) {
        targets.push(Target::Sc(p));
    }
    for p in collect_html_files(workspace) {
        targets.push(Target::Html(p));
    }
    for p in collect_sae_files(workspace) {
        targets.push(Target::Sae(p));
    }
    targets.push(Target::Runtime);

    let pick = &targets[unit_idx % targets.len()];
    let (scope_key, observed): (String, Vec<RawFinding>) = match pick {
        Target::Rust(p) => (norm_rel_path(workspace, p), scan_rust_file(workspace, p)),
        Target::Sc(p) => (norm_rel_path(workspace, p), scan_sc_file(workspace, p)),
        Target::Html(p) => (norm_rel_path(workspace, p), scan_html_file(workspace, p)),
        Target::Sae(p) => (norm_rel_path(workspace, p), scan_sae_file(workspace, p)),
        Target::Runtime => (
            "__runtime_invariants__".to_string(),
            run_runtime_invariant_probes(pool),
        ),
    };

    let now = now_secs();
    let mut st = load_bug_hunt_state(workspace);
    let obs_top_action = observed
        .iter()
        .min_by_key(|r| (severity_rank(&r.severity), r.line))
        .map(|r| r.fix_proposal.clone());
    let obs_top_oracle = observed
        .iter()
        .min_by_key(|r| (severity_rank(&r.severity), r.line))
        .map(|r| r.verify_oracle.clone());
    let obs_count = observed.len();
    let crit_high_count = observed
        .iter()
        .filter(|r| r.severity == "CRITICAL" || r.severity == "HIGH")
        .count();

    let (merged, new_open, newly_fixed) =
        reconcile_findings(&st.findings, observed, now, Some(&scope_key));
    st.findings = merged;
    st.updated_ts = now;
    if st.ws_fp.is_empty() {
        st.ws_fp = compute_workspace_fingerprint(workspace);
    }
    sort_and_cap_findings(&mut st);
    let _ = save_bug_hunt_state(workspace, &st);

    let score = 60.0
        + (crit_high_count as f64) * 40.0
        + (new_open as f64) * 28.0
        + (newly_fixed as f64) * 45.0
        + ((obs_count.min(6)) as f64) * 6.0;
    let finding = format!(
        "target={} obs={} crit_high={} new_open={} newly_fixed={}",
        scope_key, obs_count, crit_high_count, new_open, newly_fixed
    );
    let action = obs_top_action.unwrap_or_else(|| {
        if newly_fixed > 0 {
            format!("Verified {} fix(es) in {}", newly_fixed, scope_key)
        } else {
            format!("Clean bug-hunt verification pass on {}", scope_key)
        }
    });
    let oracle = obs_top_oracle.unwrap_or_else(|| "U:deep(bugs)".to_string());

    BugUnitOutcome {
        score,
        target: scope_key,
        finding,
        action,
        oracle,
        new_open_bugs: new_open,
        newly_fixed_bugs: newly_fixed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scan_rust_file_catches_expect_ignores_self_expect() {
        let tmp = std::env::temp_dir().join(format!("stackc_bug_hunt_expect_{}.rs", std::process::id()));
        let sample = "\
pub fn bad_one(opt: Option<u32>) -> u32 { opt.expect(\"boom\") }\n\
pub fn ok_parser(p: &mut P) -> u32 { p.expect(tok) }\n\
pub fn ok_self(self: &mut P) -> u32 { self.expect(tok) }\n\
pub fn ok_safe(opt: Option<u32>) -> u32 { opt.unwrap_or_else(|| 0) }\n";
        let _ = fs::write(&tmp, sample);
        let findings = scan_rust_file(&std::env::temp_dir(), &tmp);
        let _ = fs::remove_file(&tmp);
        let panic_lines: Vec<usize> = findings
            .iter()
            .filter(|f| f.category == "rust_panic_risk")
            .map(|f| f.line)
            .collect();
        assert!(panic_lines.contains(&1), "expected line 1 .expect to be flagged: {:?}", findings);
        assert!(!panic_lines.contains(&3), "self.expect should not be flagged: {:?}", findings);
        assert!(!panic_lines.contains(&4), "unwrap_or_else should not be flagged: {:?}", findings);
    }

    #[test]
    fn test_scan_rust_file_ignores_multiline_raw_string_templates() {
        let tmp = std::env::temp_dir().join(format!("stackc_bug_hunt_raw_{}.rs", std::process::id()));
        let sample = "\
pub fn template() -> &'static str {\n\
    r#\"\n\
    fn embedded() { opt.unwrap(); let _ = fs::write(\"a\", \"b\"); }\n\
    \"#\n\
}\n";
        let _ = fs::write(&tmp, sample);
        let findings = scan_rust_file(&std::env::temp_dir(), &tmp);
        let _ = fs::remove_file(&tmp);
        assert!(findings.is_empty(), "raw template should not trigger findings: {:?}", findings);
    }

    #[test]
    fn test_scan_rust_file_new_cuda_rwlock_unsafe_and_rename_detectors() {
        let tmp = std::env::temp_dir().join(format!("stackc_bug_hunt_new_{}.rs", std::process::id()));
        let sample = "\
pub fn bad_cuda(mut s: usize) {\n\
    let _ = cu_stream_create(&mut s, 0);\n\
    let _ = cu_begin_cap(s, 0);\n\
    let _ = cu_stream_create(&mut s, 1);\n\
    let _ = cu_begin_cap(s, 1);\n\
}\n\
pub fn bad_locks(r: std::sync::RwLock<u32>) {\n\
    let _a = r.read().unwrap();\n\
    let _b = r.write().expect(\"lock\");\n\
}\n\
pub unsafe fn copy_checks(src: *const u8, dst: *mut u8) {\n\
    std::ptr::copy_nonoverlapping(src, dst, 4);\n\
    // SAFETY: caller guarantees valid non-overlapping 4 bytes.\n\
    std::ptr::copy_nonoverlapping(src, dst, 4);\n\
}\n\
pub fn bad_rename(a: &std::path::Path, b: &std::path::Path) {\n\
    let _ = std::fs::rename(a, b);\n\
}\n";
        let _ = fs::write(&tmp, sample);
        let findings = scan_rust_file(&std::env::temp_dir(), &tmp);
        let _ = fs::remove_file(&tmp);

        let cuda_lines: Vec<usize> = findings
            .iter()
            .filter(|f| f.category == "cuda_stream_concurrency")
            .map(|f| f.line)
            .collect();
        assert_eq!(cuda_lines, vec![2, 3], "findings={:?}", findings);

        let lock_med: Vec<usize> = findings
            .iter()
            .filter(|f| f.category == "rust_panic_risk" && f.severity == "MEDIUM")
            .map(|f| f.line)
            .collect();
        assert_eq!(lock_med, vec![8, 9], "findings={:?}", findings);

        let unsafe_lines: Vec<usize> = findings
            .iter()
            .filter(|f| f.category == "rust_unsafe_ffi")
            .map(|f| f.line)
            .collect();
        assert_eq!(unsafe_lines, vec![12], "findings={:?}", findings);

        let rename_lines: Vec<usize> = findings
            .iter()
            .filter(|f| f.category == "rust_error_swallow")
            .map(|f| f.line)
            .collect();
        assert_eq!(rename_lines, vec![17], "findings={:?}", findings);
    }

    #[test]
    fn test_scan_rust_file_catches_uncached_loadlibrary_leak() {
        let dir = std::env::temp_dir();
        let bad = dir.join(format!("stackc_bug_hunt_dll_bad_{}.rs", std::process::id()));
        let good_once = dir.join(format!("stackc_bug_hunt_dll_once_{}.rs", std::process::id()));
        let good_free = dir.join(format!("stackc_bug_hunt_dll_free_{}.rs", std::process::id()));

        let _ = fs::write(
            &bad,
            "extern \"system\" { fn LoadLibraryA(n: *const u8) -> isize; }\n\
             pub unsafe fn leak() -> isize { LoadLibraryA(b\"foo.dll\\0\".as_ptr()) }\n",
        );
        let _ = fs::write(
            &good_once,
            "extern \"system\" { fn LoadLibraryA(n: *const u8) -> isize; }\n\
             pub unsafe fn cached() -> isize {\n\
                 static M: std::sync::OnceLock<isize> = std::sync::OnceLock::new();\n\
                 *M.get_or_init(|| LoadLibraryA(b\"foo.dll\\0\".as_ptr()))\n\
             }\n",
        );
        let _ = fs::write(
            &good_free,
            "extern \"system\" { fn LoadLibraryA(n: *const u8) -> isize; fn FreeLibrary(h: isize) -> i32; }\n\
             pub unsafe fn paired() { let h = LoadLibraryA(b\"foo.dll\\0\".as_ptr()); if h != 0 { let _ = FreeLibrary(h); } }\n",
        );

        let f_bad = scan_rust_file(&dir, &bad);
        let f_once = scan_rust_file(&dir, &good_once);
        let f_free = scan_rust_file(&dir, &good_free);
        let _ = fs::remove_file(&bad);
        let _ = fs::remove_file(&good_once);
        let _ = fs::remove_file(&good_free);

        assert!(
            f_bad.iter().any(|f| f.category == "win32_dll_leak" && f.line == 2),
            "expected win32_dll_leak at line 2: {:?}",
            f_bad
        );
        assert!(
            !f_once.iter().any(|f| f.category == "win32_dll_leak"),
            "OnceLock-cached LoadLibraryA should be clean: {:?}",
            f_once
        );
        assert!(
            !f_free.iter().any(|f| f.category == "win32_dll_leak"),
            "FreeLibrary-paired LoadLibraryA should be clean: {:?}",
            f_free
        );
    }
}

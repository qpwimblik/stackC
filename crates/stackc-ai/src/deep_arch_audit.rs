//! Offline Codebase Architectural Optimization & Upgrade Hunter (`DEEP_CALC_ARCH_UPGRADES.txt`,
//! format `DCAU1`) for `sc_top_runs_deep_calc` and `sc_top_runs`.
//!
//! Analyzes the workspace AST/source structure continuously and offline across:
//! 1. Monolith & giant-function decomposition (`arch_monolith_split`, >=2200 LOC or >=350-LOC fn)
//! 2. Static crate/stackc import dependency graph, circular imports (`arch_dep_cycle`), and
//!    high fan-out coupling hubs (`arch_coupling_hub`)
//! 3. Cross-file duplicated function/FFI boilerplate (`arch_dup_boilerplate`)
//! 4. Hot-path nested-loop heap allocations (`arch_hot_alloc`)
//! 5. Duplicate asset / SAE alias consolidation (`arch_asset_dedup`)

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use stackc::deep_io::{
    append_progress_log_entry, compute_workspace_fingerprint, now_secs, read_text_lossy,
    rust_raw_str_prefix, sanitize_slash, write_atomic_str,
};
use stackc::sae;

pub const ARCH_UPGRADES_FILE: &str = "DEEP_CALC_ARCH_UPGRADES.txt";
pub const MAX_STORED_ARCH_ITEMS: usize = 160;

#[derive(Clone, Debug)]
pub struct ArchUpgrade {
    pub id: String,
    pub status: String,   // "OPEN" | "UPGRADED"
    pub priority: String, // "P0" | "P1" | "P2"
    pub category: String,
    pub target: String,
    pub metric: String,
    pub impact_roi: f64,
    pub blueprint: String,
    pub verify_oracle: String,
    pub first_ts: u64,
    pub last_ts: u64,
    pub seen_count: usize,
}

#[derive(Clone, Debug)]
pub struct ModuleGraphMetrics {
    pub module: String,
    pub file: String,
    pub loc: usize,
    pub fn_count: usize,
    pub max_fn_loc: usize,
    pub fan_in: usize,
    pub fan_out: usize,
    pub instability: f64,
}

#[derive(Clone, Debug)]
pub struct ArchAuditState {
    pub version: usize,
    pub updated_ts: u64,
    pub ws_fp: String,
    pub scans_total: usize,
    pub files_scanned: usize,
    pub arch_health: usize,
    pub open_p0: usize,
    pub open_p1: usize,
    pub open_p2: usize,
    pub upgraded_total: usize,
    pub cycles_detected: usize,
    pub dup_fn_groups: usize,
    pub monolith_files: usize,
    pub findings: Vec<ArchUpgrade>,
    pub top_hubs: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct ArchAuditSummary {
    pub exists: bool,
    pub scans_total: usize,
    pub files_scanned: usize,
    pub arch_health: usize,
    pub open_total: usize,
    pub open_p0: usize,
    pub open_p1: usize,
    pub open_p2: usize,
    pub upgraded_total: usize,
    pub cycles_detected: usize,
    pub dup_fn_groups: usize,
    pub monolith_files: usize,
    pub top_upgrade: String,
    pub ws_fp: String,
}

#[derive(Clone, Debug)]
pub struct ArchUnitOutcome {
    pub score: f64,
    pub target: String,
    pub finding: String,
    pub action: String,
    pub oracle: String,
}

#[derive(Clone, Debug)]
struct RawArchItem {
    priority: String,
    category: String,
    target: String,
    sig: String,
    metric: String,
    impact_roi: f64,
    blueprint: String,
    verify_oracle: String,
}

fn prio_rank(p: &str) -> u8 {
    match p {
        "P0" => 0,
        "P1" => 1,
        "P2" => 2,
        _ => 3,
    }
}

fn make_arch_id(cat: &str, target: &str, sig: &str) -> String {
    let digest = sae::sc_sha256_str(&format!("{}|{}|{}", cat, target, sig));
    let cat_short: String = cat
        .strip_prefix("arch_")
        .unwrap_or(cat)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .take(12)
        .collect();
    let hex8: String = digest.chars().take(8).collect();
    format!("arch_{}_{}", cat_short, hex8)
}

fn recompute_arch_counts(st: &mut ArchAuditState) {
    let mut p0 = 0usize;
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    let mut upg = 0usize;
    for f in &st.findings {
        if f.status == "OPEN" {
            match f.priority.as_str() {
                "P0" => p0 += 1,
                "P1" => p1 += 1,
                _ => p2 += 1,
            }
        } else if f.status == "UPGRADED" {
            upg += 1;
        }
    }
    st.open_p0 = p0;
    st.open_p1 = p1;
    st.open_p2 = p2;
    st.upgraded_total = upg;
    let penalty = p0 * 10 + p1 * 2 + (p2 / 2);
    st.arch_health = 100usize.saturating_sub(penalty).clamp(20, 100);
}

fn sort_and_cap_arch(st: &mut ArchAuditState) {
    st.findings.sort_by(|a, b| {
        let ao = if a.status == "OPEN" { 0u8 } else { 1u8 };
        let bo = if b.status == "OPEN" { 0u8 } else { 1u8 };
        ao.cmp(&bo)
            .then_with(|| prio_rank(&a.priority).cmp(&prio_rank(&b.priority)))
            .then_with(|| {
                b.impact_roi
                    .partial_cmp(&a.impact_roi)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.target.cmp(&b.target))
            .then_with(|| a.id.cmp(&b.id))
    });
    if st.findings.len() > MAX_STORED_ARCH_ITEMS {
        st.findings.truncate(MAX_STORED_ARCH_ITEMS);
    }
    recompute_arch_counts(st);
}

pub fn load_arch_audit_state(workspace: &Path) -> ArchAuditState {
    let ws_fp = compute_workspace_fingerprint(workspace);
    let Some(txt) = read_text_lossy(&workspace.join(ARCH_UPGRADES_FILE)) else {
        return ArchAuditState {
            version: 1,
            updated_ts: 0,
            ws_fp,
            scans_total: 0,
            files_scanned: 0,
            arch_health: 100,
            open_p0: 0,
            open_p1: 0,
            open_p2: 0,
            upgraded_total: 0,
            cycles_detected: 0,
            dup_fn_groups: 0,
            monolith_files: 0,
            findings: Vec::new(),
            top_hubs: Vec::new(),
        };
    };

    let mut version = 1usize;
    let mut updated_ts = 0u64;
    let mut parsed_fp = ws_fp.clone();
    let mut scans_total = 0usize;
    let mut files_scanned = 0usize;
    let mut cycles_detected = 0usize;
    let mut dup_fn_groups = 0usize;
    let mut monolith_files = 0usize;
    let mut findings = Vec::new();
    let mut top_hubs = Vec::new();
    let mut saw_header = false;

    for line in txt.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("DCAU1|") {
            saw_header = true;
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "ver" => version = v.parse().unwrap_or(1),
                        "updated" => updated_ts = v.parse().unwrap_or(0),
                        "ws_fp" => parsed_fp = v.to_string(),
                        "scans" => scans_total = v.parse().unwrap_or(0),
                        "files" => files_scanned = v.parse().unwrap_or(0),
                        "cycles" => cycles_detected = v.parse().unwrap_or(0),
                        "dups" => dup_fn_groups = v.parse().unwrap_or(0),
                        "monoliths" => monolith_files = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = t.strip_prefix("HUB|") {
            top_hubs.push(rest.to_string());
        } else if let Some(rest) = t.strip_prefix("ARCH|") {
            let p: Vec<&str> = rest.split('|').collect();
            if p.len() >= 12 {
                findings.push(ArchUpgrade {
                    id: p[0].to_string(),
                    status: p[1].to_string(),
                    priority: p[2].to_string(),
                    category: p[3].to_string(),
                    target: p[4].to_string(),
                    metric: p[5].to_string(),
                    impact_roi: p[6].parse().unwrap_or(1.5),
                    first_ts: p[7].parse().unwrap_or(0),
                    last_ts: p[8].parse().unwrap_or(0),
                    seen_count: p[9].parse().unwrap_or(1),
                    blueprint: p[10].to_string(),
                    verify_oracle: p[11..].join("/"),
                });
            }
        }
    }

    if !saw_header {
        return ArchAuditState {
            version: 1,
            updated_ts: 0,
            ws_fp,
            scans_total: 0,
            files_scanned: 0,
            arch_health: 100,
            open_p0: 0,
            open_p1: 0,
            open_p2: 0,
            upgraded_total: 0,
            cycles_detected: 0,
            dup_fn_groups: 0,
            monolith_files: 0,
            findings: Vec::new(),
            top_hubs: Vec::new(),
        };
    }

    let mut st = ArchAuditState {
        version,
        updated_ts,
        ws_fp: parsed_fp,
        scans_total,
        files_scanned,
        arch_health: 100,
        open_p0: 0,
        open_p1: 0,
        open_p2: 0,
        upgraded_total: 0,
        cycles_detected,
        dup_fn_groups,
        monolith_files,
        findings,
        top_hubs,
    };
    recompute_arch_counts(&mut st);
    st
}

pub fn save_arch_audit_state(workspace: &Path, st: &ArchAuditState) -> Result<(), String> {
    let mut lines = Vec::with_capacity(st.findings.len() + st.top_hubs.len() + 4);
    lines.push("# sc_top_runs_deep_calc automated codebase architectural optimization & upgrade ledger".to_string());
    lines.push(format!(
        "DCAU1|ver={}|updated={}|ws_fp={}|scans={}|files={}|health={}|p0={}|p1={}|p2={}|upgraded={}|cycles={}|dups={}|monoliths={}",
        st.version,
        st.updated_ts,
        sanitize_slash(&st.ws_fp),
        st.scans_total,
        st.files_scanned,
        st.arch_health,
        st.open_p0,
        st.open_p1,
        st.open_p2,
        st.upgraded_total,
        st.cycles_detected,
        st.dup_fn_groups,
        st.monolith_files
    ));
    for hub in &st.top_hubs {
        lines.push(format!("HUB|{}", sanitize_slash(hub)));
    }
    for f in &st.findings {
        lines.push(format!(
            "ARCH|{}|{}|{}|{}|{}|{}|{:.2}|{}|{}|{}|{}|{}",
            sanitize_slash(&f.id),
            sanitize_slash(&f.status),
            sanitize_slash(&f.priority),
            sanitize_slash(&f.category),
            sanitize_slash(&f.target),
            sanitize_slash(&f.metric),
            f.impact_roi,
            f.first_ts,
            f.last_ts,
            f.seen_count,
            sanitize_slash(&f.blueprint),
            sanitize_slash(&f.verify_oracle)
        ));
    }
    write_atomic_str(&workspace.join(ARCH_UPGRADES_FILE), &(lines.join("\n") + "\n"))
}

pub fn format_arch_audit_compact(st: &ArchAuditState) -> String {
    let open_total = st.open_p0 + st.open_p1 + st.open_p2;
    let top = st
        .findings
        .iter()
        .find(|f| f.status == "OPEN")
        .map(|f| format!("{}({})", f.id, f.target))
        .unwrap_or_else(|| "none".to_string());
    format!(
        "health={}/100|open={}(P0={}/P1={}/P2={})|upgraded={}|monoliths={}|dups={}|cycles={}|files={}|top={}",
        st.arch_health,
        open_total,
        st.open_p0,
        st.open_p1,
        st.open_p2,
        st.upgraded_total,
        st.monolith_files,
        st.dup_fn_groups,
        st.cycles_detected,
        st.files_scanned,
        top
    )
}

pub fn read_arch_audit_summary(workspace: &Path) -> ArchAuditSummary {
    let path = workspace.join(ARCH_UPGRADES_FILE);
    if !path.is_file() {
        return ArchAuditSummary::default();
    }
    let st = load_arch_audit_state(workspace);
    let open_total = st.open_p0 + st.open_p1 + st.open_p2;
    let top_upgrade = st
        .findings
        .iter()
        .find(|f| f.status == "OPEN")
        .map(|f| format!("[{}] {} -> {}", f.priority, f.target, f.blueprint))
        .unwrap_or_else(|| "none".to_string());
    ArchAuditSummary {
        exists: st.scans_total > 0 || !st.findings.is_empty(),
        scans_total: st.scans_total,
        files_scanned: st.files_scanned,
        arch_health: st.arch_health,
        open_total,
        open_p0: st.open_p0,
        open_p1: st.open_p1,
        open_p2: st.open_p2,
        upgraded_total: st.upgraded_total,
        cycles_detected: st.cycles_detected,
        dup_fn_groups: st.dup_fn_groups,
        monolith_files: st.monolith_files,
        top_upgrade,
        ws_fp: st.ws_fp,
    }
}

fn collect_rust_files(workspace: &Path) -> Vec<PathBuf> {
    stackc::deep_io::collect_rust_files(workspace)
}

fn norm_rel_path(workspace: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(workspace).unwrap_or(path);
    rel.to_string_lossy().replace('\\', "/")
}

fn strip_line_braces(
    s: &str,
    in_block_comment: &mut bool,
    in_raw_hashes: &mut Option<usize>,
) -> (i32, i32, String) {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut opens = 0i32;
    let mut closes = 0i32;
    let mut code = String::with_capacity(s.len());

    while i < bytes.len() {
        if let Some(h) = *in_raw_hashes {
            if bytes[i] == b'"'
                && i + 1 + h <= bytes.len()
                && bytes[i + 1..i + 1 + h].iter().all(|&c| c == b'#')
            {
                *in_raw_hashes = None;
                code.push('"');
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
            break;
        }
        if let Some((h, next_i)) = rust_raw_str_prefix(bytes, i) {
            *in_raw_hashes = Some(h);
            code.push('"');
            i = next_i;
            continue;
        }
        let b = bytes[i];
        if b == b'\'' {
            if i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'' {
                code.push_str(&s[i..i + 4]);
                i += 4;
                continue;
            }
            if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                code.push_str(&s[i..i + 3]);
                i += 3;
                continue;
            }
        }
        if b == b'"' {
            code.push('"');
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
            code.push('"');
            continue;
        }
        if b == b'{' {
            opens += 1;
        } else if b == b'}' {
            closes += 1;
        }
        code.push(b as char);
        i += 1;
    }

    (opens, closes, code)
}

fn is_trivial_fn_name(name: &str) -> bool {
    matches!(
        name,
        "main"
            | "new"
            | "default"
            | "fmt"
            | "drop"
            | "clone"
            | "from"
            | "into"
            | "len"
            | "is_empty"
            | "clear"
            | "reset"
            | "step"
            | "render"
            | "update"
            | "draw"
            | "init"
            | "run"
            | "parse"
            | "eval"
            | "load"
            | "save"
            | "add"
            | "sub"
            | "mul"
            | "dot"
            | "cross"
            | "norm"
            | "clamp"
            | "lerp"
            | "mix"
            | "push"
            | "pop"
            | "get"
            | "set"
            | "hash"
            | "eq"
            | "cmp"
            | "partial_cmp"
            | "index"
            | "name"
            | "label"
            | "open"
            | "start"
            | "stop"
            | "resize"
            | "as_str"
            | "from_str"
            | "cycle"
    )
}

fn extract_use_targets(code: &str, prefix: &str, deps: &mut BTreeSet<String>) {
    let mut rest = code;
    while let Some(pos) = rest.find(prefix) {
        let after = &rest[pos + prefix.len()..];
        let trimmed = after.trim_start();
        if trimmed.starts_with('{') {
            if let Some(close) = trimmed.find('}') {
                for part in trimmed[1..close].split(',') {
                    let item = part.trim().split("::").next().unwrap_or("").trim();
                    let mod_name: String = item
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    if !mod_name.is_empty() && mod_name != "self" {
                        deps.insert(mod_name);
                    }
                }
            }
        } else {
            let mod_name: String = trimmed
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !mod_name.is_empty() && mod_name != "self" {
                deps.insert(mod_name);
            }
        }
        rest = after;
    }
}

fn parse_fn_decl_name(trimmed: &str) -> Option<String> {
    let mut s = trimmed;
    for kw in ["pub(crate) ", "pub(super) ", "pub ", "async ", "unsafe ", "const ", "inline "] {
        if let Some(r) = s.strip_prefix(kw) {
            s = r.trim_start();
        }
    }
    let after_fn = s.strip_prefix("fn ")?;
    let name: String = after_fn
        .trim_start()
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if name.len() >= 4 {
        Some(name)
    } else {
        None
    }
}

#[derive(Clone, Debug)]
struct ParsedRustArchFile {
    rel_path: String,
    module_name: String,
    is_internal: bool,
    loc: usize,
    fn_count: usize,
    max_fn_loc: usize,
    max_fn_name: String,
    top_prefix: String,
    deps: BTreeSet<String>,
    fn_defs: Vec<(String, usize, usize)>, // (name, start_line, body_loc)
    hot_allocs: Vec<(usize, String)>,
}

fn inspect_rust_file_arch(workspace: &Path, abs_path: &Path) -> Option<ParsedRustArchFile> {
    let txt = fs::read_to_string(abs_path).ok()?;
    let rel_path = norm_rel_path(workspace, abs_path);
    let is_internal = !rel_path.starts_with("src/bin/")
        && !rel_path.contains("/src/bin/")
        && rel_path != "src/lib.rs"
        && !rel_path.ends_with("/src/lib.rs");
    let module_name = abs_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("mod")
        .to_string();

    let is_hot_file = matches!(
        rel_path.as_str(),
        "src/ecstatica_engine.rs"
            | "src/hf_tspline_analytic.rs"
            | "src/hf_particulate.rs"
            | "src/hyperfocal.rs"
            | "src/vm.rs"
            | "src/optimizer.rs"
            | "src/codegen.rs"
            | "src/deep_brains.rs"
            | "crates/stackc-ai/src/deep_brains.rs"
    );

    let mut loc = 0usize;
    let mut fn_count = 0usize;
    let mut prefix_counts: HashMap<String, usize> = HashMap::new();
    let mut deps = BTreeSet::new();
    let mut fn_defs = Vec::new();
    let mut hot_allocs = Vec::new();

    let mut in_block_comment = false;
    let mut in_raw_hashes: Option<usize> = None;
    let mut pending_cfg_test = false;
    let mut test_brace_depth = 0i32;
    let mut brace_depth = 0i32;
    let mut loop_depths: Vec<i32> = Vec::new();

    let mut cur_fn: Option<(String, usize, i32, usize)> = None; // (name, start_line, base_depth, count)
    let mut max_fn_loc = 0usize;
    let mut max_fn_name = String::new();

    for (idx, raw) in txt.lines().enumerate() {
        let lineno = idx + 1;
        let (opens, closes, code) =
            strip_line_braces(raw, &mut in_block_comment, &mut in_raw_hashes);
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
            } else if opens > 0 || (!trimmed.is_empty() && !trimmed.starts_with('#') && trimmed.ends_with(';')) {
                pending_cfg_test = false;
                continue;
            }
        }

        if !trimmed.is_empty() {
            loc += 1;
        }

        if code.contains("use crate::") {
            extract_use_targets(&code, "use crate::", &mut deps);
        }
        if code.contains("crate::") && !code.contains("use crate::") {
            extract_use_targets(&code, "crate::", &mut deps);
        }
        if code.contains("use stackc::") {
            extract_use_targets(&code, "use stackc::", &mut deps);
        }
        if code.contains("stackc::") && !code.contains("use stackc::") {
            extract_use_targets(&code, "stackc::", &mut deps);
        }
        for cpfx in [
            "stackc_lm::",
            "stackc_ai::",
            "stackc_bot::",
            "stackc_hyperwin::",
            "stackc_dos::",
            "stackc_games::",
        ] {
            if code.contains(cpfx) {
                let use_pfx = format!("use {}", cpfx);
                if code.contains(&use_pfx) {
                    extract_use_targets(&code, &use_pfx, &mut deps);
                } else {
                    extract_use_targets(&code, cpfx, &mut deps);
                }
            }
        }

        if brace_depth <= 1 {
            if let Some(fname) = parse_fn_decl_name(trimmed) {
                fn_count += 1;
                if let Some((pfx, _)) = fname.split_once('_') {
                    if pfx.len() >= 2 {
                        *prefix_counts.entry(pfx.to_string()).or_insert(0) += 1;
                    }
                }
                if cur_fn.is_none() && (trimmed.contains('{') || !trimmed.ends_with(';')) {
                    cur_fn = Some((fname, lineno, brace_depth, 1));
                }
            }
        }

        if is_hot_file {
            if trimmed.starts_with("for ") || trimmed.starts_with("while ") || trimmed == "loop {" || trimmed.starts_with("loop ") {
                if opens > closes {
                    loop_depths.push(brace_depth + 1);
                }
            }
            if loop_depths.len() >= 2
                && (code.contains("Vec::new()")
                    || code.contains("format!(")
                    || code.contains(".to_string()"))
            {
                if hot_allocs.len() < 4 {
                    hot_allocs.push((lineno, trimmed.chars().take(64).collect()));
                }
            }
        }

        let next_depth = (brace_depth + opens - closes).max(0);
        if let Some((ref name, start_ln, base_d, ref mut lines_in_fn)) = cur_fn {
            if lineno > start_ln && !trimmed.is_empty() {
                *lines_in_fn += 1;
            }
            if next_depth <= base_d && closes > 0 {
                let flen = *lines_in_fn;
                if flen > max_fn_loc {
                    max_fn_loc = flen;
                    max_fn_name = name.clone();
                }
                if !is_trivial_fn_name(name) && flen >= 6 {
                    fn_defs.push((name.clone(), start_ln, flen));
                }
                cur_fn = None;
            }
        }
        while let Some(&ld) = loop_depths.last() {
            if next_depth < ld {
                loop_depths.pop();
            } else {
                break;
            }
        }
        brace_depth = next_depth;
    }

    deps.remove(&module_name);
    let top_prefix = prefix_counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .map(|(k, c)| format!("{}_*({})", k, c))
        .unwrap_or_else(|| "mixed".to_string());

    Some(ParsedRustArchFile {
        rel_path,
        module_name,
        is_internal,
        loc,
        fn_count,
        max_fn_loc,
        max_fn_name,
        top_prefix,
        deps,
        fn_defs,
        hot_allocs,
    })
}

fn find_internal_cycles(adj: &BTreeMap<String, BTreeSet<String>>) -> Vec<Vec<String>> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Color {
        White,
        Gray,
        Black,
    }
    let mut color: HashMap<String, Color> = adj.keys().map(|k| (k.clone(), Color::White)).collect();
    let mut stack = Vec::new();
    let mut cycles = Vec::new();
    let mut seen_sigs = HashSet::new();

    fn dfs(
        u: &str,
        adj: &BTreeMap<String, BTreeSet<String>>,
        color: &mut HashMap<String, Color>,
        stack: &mut Vec<String>,
        cycles: &mut Vec<Vec<String>>,
        seen_sigs: &mut HashSet<String>,
    ) {
        color.insert(u.to_string(), Color::Gray);
        stack.push(u.to_string());
        if let Some(nbrs) = adj.get(u) {
            for v in nbrs {
                match color.get(v).copied().unwrap_or(Color::Black) {
                    Color::White => dfs(v, adj, color, stack, cycles, seen_sigs),
                    Color::Gray => {
                        if let Some(pos) = stack.iter().position(|x| x == v) {
                            let mut cyc = stack[pos..].to_vec();
                            let mut canon = cyc.clone();
                            canon.sort();
                            let sig = canon.join(",");
                            if seen_sigs.insert(sig) {
                                cyc.push(v.clone());
                                cycles.push(cyc);
                            }
                        }
                    }
                    Color::Black => {}
                }
            }
        }
        stack.pop();
        color.insert(u.to_string(), Color::Black);
    }

    for node in adj.keys() {
        if color.get(node).copied().unwrap_or(Color::Black) == Color::White {
            dfs(node, adj, &mut color, &mut stack, &mut cycles, &mut seen_sigs);
        }
    }
    cycles
}

fn read_sae_dup_signal(workspace: &Path) -> Option<(usize, String)> {
    let txt = read_text_lossy(&workspace.join("DEEP_CALC_KB.txt"))?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("SAE|") {
            let mut dup_grp = 0usize;
            let mut reclaim = String::new();
            for p in rest.split('|') {
                if let Some(v) = p.strip_prefix("dup_grp=") {
                    dup_grp = v.trim().parse().unwrap_or(0);
                } else if let Some(v) = p.strip_prefix("dup_reclaim=") {
                    reclaim = v.trim().to_string();
                }
            }
            if dup_grp > 0 {
                return Some((dup_grp, reclaim));
            }
        }
    }
    None
}

fn reconcile_arch_items(
    prev: &[ArchUpgrade],
    observed: Vec<RawArchItem>,
    now: u64,
    scope_filter: Option<&str>,
) -> (Vec<ArchUpgrade>, usize, usize) {
    let mut by_id: BTreeMap<String, ArchUpgrade> = BTreeMap::new();
    for f in prev {
        by_id.insert(f.id.clone(), f.clone());
    }
    let mut seen_ids = HashSet::new();
    let mut new_open = 0usize;

    for raw in observed {
        let id = make_arch_id(&raw.category, &raw.target, &raw.sig);
        seen_ids.insert(id.clone());
        match by_id.get_mut(&id) {
            Some(ex) => {
                if ex.status != "OPEN" {
                    new_open += 1;
                }
                ex.status = "OPEN".to_string();
                ex.priority = raw.priority;
                ex.category = raw.category;
                ex.target = raw.target;
                ex.metric = sanitize_slash(&raw.metric);
                ex.impact_roi = raw.impact_roi;
                ex.blueprint = sanitize_slash(&raw.blueprint);
                ex.verify_oracle = sanitize_slash(&raw.verify_oracle);
                ex.last_ts = now;
                ex.seen_count = ex.seen_count.saturating_add(1);
            }
            None => {
                new_open += 1;
                by_id.insert(
                    id.clone(),
                    ArchUpgrade {
                        id,
                        status: "OPEN".to_string(),
                        priority: raw.priority,
                        category: raw.category,
                        target: raw.target,
                        metric: sanitize_slash(&raw.metric),
                        impact_roi: raw.impact_roi,
                        blueprint: sanitize_slash(&raw.blueprint),
                        verify_oracle: sanitize_slash(&raw.verify_oracle),
                        first_ts: now,
                        last_ts: now,
                        seen_count: 1,
                    },
                );
            }
        }
    }

    let mut newly_upgraded = 0usize;
    for (id, item) in by_id.iter_mut() {
        if item.status == "OPEN" && !seen_ids.contains(id) {
            let in_scope = match scope_filter {
                Some(t) => item.target == t,
                None => true,
            };
            if in_scope {
                item.status = "UPGRADED".to_string();
                item.last_ts = now;
                newly_upgraded += 1;
            }
        }
    }

    (by_id.into_values().collect(), new_open, newly_upgraded)
}

/// Runs full offline codebase architectural optimization analysis and writes `DEEP_CALC_ARCH_UPGRADES.txt`.
pub fn run_codebase_arch_audit(
    workspace: &Path,
    force_full: bool,
) -> Result<(ArchAuditState, usize, usize), String> {
    let mut st = load_arch_audit_state(workspace);
    let ws_fp = compute_workspace_fingerprint(workspace);
    let now = now_secs();

    if !force_full && st.scans_total > 0 && st.ws_fp == ws_fp {
        st.scans_total += 1;
        st.updated_ts = now;
        save_arch_audit_state(workspace, &st)?;
        return Ok((st, 0, 0));
    }

    let files = collect_rust_files(workspace);
    let mut parsed = Vec::with_capacity(files.len());
    for p in &files {
        if let Some(pf) = inspect_rust_file_arch(workspace, p) {
            parsed.push(pf);
        }
    }

    let internal_mods: HashSet<String> = parsed
        .iter()
        .filter(|p| p.is_internal)
        .map(|p| p.module_name.clone())
        .collect();

    let mut fan_in: HashMap<String, usize> = HashMap::new();
    let mut fan_out: HashMap<String, usize> = HashMap::new();
    let mut adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for p in &parsed {
        let valid_deps: BTreeSet<String> = p
            .deps
            .iter()
            .filter(|d| internal_mods.contains(*d))
            .cloned()
            .collect();
        fan_out.insert(p.module_name.clone(), valid_deps.len());
        for d in &valid_deps {
            *fan_in.entry(d.clone()).or_insert(0) += 1;
        }
        if p.is_internal {
            adj.insert(p.module_name.clone(), valid_deps);
        }
    }

    let cycles = find_internal_cycles(&adj);
    let mut observed = Vec::new();
    let mut monolith_files = 0usize;

    // 1. Monoliths & giant single functions
    for p in &parsed {
        if p.loc >= 2200 {
            monolith_files += 1;
            let (prio, roi) = if p.loc >= 6000 {
                ("P0", 4.6)
            } else if p.loc >= 3000 {
                ("P1", 3.5)
            } else {
                ("P2", 2.4)
            };
            observed.push(RawArchItem {
                priority: prio.into(),
                category: "arch_monolith_split".into(),
                target: p.rel_path.clone(),
                sig: format!("monolith_{}", p.module_name),
                metric: format!(
                    "loc={} fns={} max_fn={}({}) cluster={}",
                    p.loc, p.fn_count, p.max_fn_name, p.max_fn_loc, p.top_prefix
                ),
                impact_roi: roi,
                blueprint: format!(
                    "Split dominant cluster `{}` / giant fn `{}` ({} LOC) from {} into focused submodule",
                    p.top_prefix, p.max_fn_name, p.max_fn_loc, p.rel_path
                ),
                verify_oracle: "U:arch(monoliths);; cargo test --release".into(),
            });
        } else if p.max_fn_loc >= 350 {
            observed.push(RawArchItem {
                priority: "P2".into(),
                category: "arch_monolith_split".into(),
                target: p.rel_path.clone(),
                sig: format!("giant_fn_{}", p.max_fn_name),
                metric: format!("max_fn={}({}) file_loc={}", p.max_fn_name, p.max_fn_loc, p.loc),
                impact_roi: 2.2,
                blueprint: format!(
                    "Decompose {} LOC function `{}` in {} into cohesive stage helpers",
                    p.max_fn_loc, p.max_fn_name, p.rel_path
                ),
                verify_oracle: "U:arch(monoliths);; cargo test --release".into(),
            });
        }
    }

    // 2. Circular dependencies
    for cyc in &cycles {
        let chain = cyc.join(" -> ");
        observed.push(RawArchItem {
            priority: "P0".into(),
            category: "arch_dep_cycle".into(),
            target: format!("src/{}.rs", cyc[0]),
            sig: format!("cycle_{}", cyc.join("_")),
            metric: format!("cycle_len={} path={}", cyc.len().saturating_sub(1), chain),
            impact_roi: 4.8,
            blueprint: format!("Break circular module dependency `{}` via shared core trait/data module", chain),
            verify_oracle: "U:arch(graph);; cargo test --release".into(),
        });
    }

    // 3. Coupling hubs (fan_out >= 11)
    let mut graph_rows = Vec::new();
    for p in &parsed {
        let fi = fan_in.get(&p.module_name).copied().unwrap_or(0);
        let fo = fan_out.get(&p.module_name).copied().unwrap_or(0);
        let inst = if fi + fo > 0 {
            (fo as f64) / ((fi + fo) as f64)
        } else {
            0.0
        };
        graph_rows.push(ModuleGraphMetrics {
            module: p.module_name.clone(),
            file: p.rel_path.clone(),
            loc: p.loc,
            fn_count: p.fn_count,
            max_fn_loc: p.max_fn_loc,
            fan_in: fi,
            fan_out: fo,
            instability: inst,
        });
        if fo >= 11 {
            observed.push(RawArchItem {
                priority: "P1".into(),
                category: "arch_coupling_hub".into(),
                target: p.rel_path.clone(),
                sig: format!("hub_fo_{}", p.module_name),
                metric: format!("fan_out={} fan_in={} inst={:.2} loc={}", fo, fi, inst, p.loc),
                impact_roi: 3.1,
                blueprint: format!(
                    "Introduce thin facade/trait boundary to reduce {} internal module fan-out ({}) in {}",
                    p.module_name, fo, p.rel_path
                ),
                verify_oracle: "U:arch(graph)".into(),
            });
        }
    }
    graph_rows.sort_by(|a, b| (b.fan_in + b.fan_out).cmp(&(a.fan_in + a.fan_out)).then_with(|| b.loc.cmp(&a.loc)));
    let top_hubs: Vec<String> = graph_rows
        .iter()
        .take(8)
        .map(|g| format!("{}:loc={},in={},out={},I={:.2}", g.file, g.loc, g.fan_in, g.fan_out, g.instability))
        .collect();

    // 4. Cross-file duplicated function boilerplate
    let mut by_fn: BTreeMap<String, Vec<(String, usize, usize)>> = BTreeMap::new();
    for p in &parsed {
        for (fn_name, start_ln, flen) in &p.fn_defs {
            by_fn
                .entry(fn_name.clone())
                .or_default()
                .push((p.rel_path.clone(), *start_ln, *flen));
        }
    }
    let mut dup_groups = 0usize;
    for (fn_name, occs) in &by_fn {
        let mut distinct_files: Vec<String> = occs.iter().map(|(f, _, _)| f.clone()).collect();
        distinct_files.sort();
        distinct_files.dedup();
        if distinct_files.len() >= 2 {
            dup_groups += 1;
            let tot_loc: usize = occs.iter().map(|(_, _, l)| *l).sum();
            let prio = if distinct_files.len() >= 3 || tot_loc >= 60 {
                "P1"
            } else {
                "P2"
            };
            let roi = (2.1 + (distinct_files.len() as f64) * 0.45 + (tot_loc as f64) * 0.01).clamp(2.1, 4.3);
            observed.push(RawArchItem {
                priority: prio.into(),
                category: "arch_dup_boilerplate".into(),
                target: distinct_files[0].clone(),
                sig: format!("dup_fn_{}", fn_name),
                metric: format!("copies={} tot_loc={} files=[{}]", distinct_files.len(), tot_loc, distinct_files.join(",")),
                impact_roi: roi,
                blueprint: format!(
                    "Consolidate `{}` ({} copies, ~{} LOC) across [{}] into a shared helper module",
                    fn_name,
                    distinct_files.len(),
                    tot_loc,
                    distinct_files.join(", ")
                ),
                verify_oracle: "U:arch(dups);; cargo test --release".into(),
            });
        }
    }

    // 5. Hot-path nested-loop allocations
    for p in &parsed {
        if !p.hot_allocs.is_empty() {
            let lines_s: Vec<String> = p.hot_allocs.iter().map(|(ln, _)| format!("L{}", ln)).collect();
            observed.push(RawArchItem {
                priority: "P1".into(),
                category: "arch_hot_alloc".into(),
                target: p.rel_path.clone(),
                sig: format!("hot_alloc_{}", p.module_name),
                metric: format!("hits={} at=[{}]", p.hot_allocs.len(), lines_s.join(",")),
                impact_roi: 3.4,
                blueprint: format!(
                    "Hoist or reuse preallocated scratch buffers at {} in {} to eliminate nested-loop heap churn",
                    lines_s.join(","),
                    p.rel_path
                ),
                verify_oracle: "Y:ecstatica(models_profile);; U:arch(status)".into(),
            });
        }
    }

    // 6. SAE asset alias deduplication opportunity
    if let Some((dup_grp, reclaim)) = read_sae_dup_signal(workspace) {
        observed.push(RawArchItem {
            priority: "P1".into(),
            category: "arch_asset_dedup".into(),
            target: "examples/+games/".into(),
            sig: format!("sae_dup_grp_{}", dup_grp),
            metric: format!("dup_groups={} reclaim={}", dup_grp, reclaim),
            impact_roi: 3.9,
            blueprint: format!(
                "Replace {} duplicate SHA-256 SAE bundle groups ({}) with shared alias manifest references",
                dup_grp, reclaim
            ),
            verify_oracle: "A:audit(all)".into(),
        });
    }

    let (merged, new_open, newly_upgraded) = reconcile_arch_items(&st.findings, observed, now, None);
    st.findings = merged;
    st.scans_total += 1;
    st.files_scanned = parsed.len();
    st.cycles_detected = cycles.len();
    st.dup_fn_groups = dup_groups;
    st.monolith_files = monolith_files;
    st.top_hubs = top_hubs;
    st.updated_ts = now;
    st.ws_fp = ws_fp;
    sort_and_cap_arch(&mut st);
    save_arch_audit_state(workspace, &st)?;

    if newly_upgraded > 0 || (st.scans_total == 1 && (st.open_p0 + st.open_p1) > 0) {
        let note = format!(
            "arch_audit|health={}/100|open_p0={}|open_p1={}|monoliths={}|dups={}|upgraded_now={}",
            st.arch_health, st.open_p0, st.open_p1, st.monolith_files, st.dup_fn_groups, newly_upgraded
        );
        let _ = append_progress_log_entry(workspace, "sc_top_runs_deep_calc", "ARCH_UPGRADE", &note);
    }

    Ok((st, new_open, newly_upgraded))
}

/// Incremental unit evaluator used by `opt_html_monolith_trimmer` odd units.
pub fn eval_arch_audit_unit(workspace: &Path, unit_idx: usize) -> ArchUnitOutcome {
    let files = collect_rust_files(workspace);
    if files.is_empty() {
        return ArchUnitOutcome {
            score: 45.0,
            target: "arch_scanner".into(),
            finding: "no_rust_sources".into(),
            action: "Add Rust sources to run architectural metrics".into(),
            oracle: "U:arch(status)".into(),
        };
    }
    let p = &files[unit_idx % files.len()];
    if let Some(pf) = inspect_rust_file_arch(workspace, p) {
        let bloat_roi = if pf.loc >= 2200 {
            ((pf.loc as f64) / 600.0).min(12.0)
        } else {
            ((pf.loc as f64) / 1000.0).min(3.0)
        };
        let fn_roi = ((pf.max_fn_loc as f64) / 120.0).min(6.0);
        let score = 60.0 + bloat_roi * 8.0 + fn_roi * 6.0 + (pf.deps.len() as f64) * 1.5;
        let action = if pf.loc >= 2200 || pf.max_fn_loc >= 300 {
            format!(
                "Extract `{}` / max_fn `{}` ({} LOC) from {} into focused module",
                pf.top_prefix, pf.max_fn_name, pf.max_fn_loc, pf.rel_path
            )
        } else {
            format!(
                "Verified healthy modular structure on {} ({} LOC, {} deps)",
                pf.rel_path,
                pf.loc,
                pf.deps.len()
            )
        };
        return ArchUnitOutcome {
            score,
            target: pf.rel_path.clone(),
            finding: format!(
                "{} loc={} fns={} max_fn={}({}) deps={}",
                pf.rel_path,
                pf.loc,
                pf.fn_count,
                pf.max_fn_name,
                pf.max_fn_loc,
                pf.deps.len()
            ),
            action,
            oracle: "U:arch(monoliths);; cargo test --release".into(),
        };
    }
    ArchUnitOutcome {
        score: 40.0,
        target: "arch_scanner".into(),
        finding: "unreadable_file".into(),
        action: "Verify file permissions".into(),
        oracle: "U:arch(status)".into(),
    }
}

/// Computes transitively affected internal Rust modules (BFS over reverse `crate::` edges)
/// and returns `(affected_modules, test_filters)` for `cargo test --profile fast-rel --lib`.
pub fn compute_affected_modules(workspace: &Path, changed_path: &str) -> (Vec<String>, Vec<String>) {
    let norm = changed_path
        .trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_string();
    let stem = Path::new(&norm)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(norm.as_str())
        .trim()
        .to_string();
    if stem.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let files = collect_rust_files(workspace);
    let mut rev_adj: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut known_lib_mods: BTreeSet<String> = BTreeSet::new();
    for p in &files {
        if let Some(pf) = inspect_rust_file_arch(workspace, p) {
            if pf.is_internal {
                known_lib_mods.insert(pf.module_name.clone());
            }
            for dep in pf.deps {
                if dep != pf.module_name {
                    rev_adj.entry(dep).or_default().insert(pf.module_name.clone());
                }
            }
        }
    }

    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut queue: Vec<String> = vec![stem.clone()];
    seen.insert(stem);
    let mut qi = 0usize;
    while qi < queue.len() && seen.len() < 48 {
        let cur = queue[qi].clone();
        qi += 1;
        if let Some(importers) = rev_adj.get(&cur) {
            for imp in importers {
                if seen.insert(imp.clone()) && seen.len() < 48 {
                    queue.push(imp.clone());
                }
            }
        }
    }

    let affected: Vec<String> = seen.into_iter().collect();
    let filters: Vec<String> = affected
        .iter()
        .filter(|m| known_lib_mods.contains(*m))
        .take(12)
        .cloned()
        .collect();
    (affected, filters)
}

#[derive(Clone, Debug)]
pub struct ArchHealAssessment {
    pub consistency: crate::deep_arch_heal::ArchConsistencyVerdict,
    pub ranked_debt: Vec<crate::deep_arch_heal::RankedArchDebt>,
    pub top_affected_modules: Vec<String>,
    pub top_test_filters: Vec<String>,
    pub seed_hex: String,
}

/// Runs closed-loop architectural self-heal triage: extracts `neural_xray_core` HyperSAT MUS
/// invariant conflicts, ranks open debt via `SWAR21` Pareto + `SqrtRlsLinUcb<8>`, and computes
/// reverse-dependent affected modules for targeted verification of the top debt item.
pub fn run_arch_self_heal_assessment(workspace: &Path) -> ArchHealAssessment {
    let st = load_arch_audit_state(workspace);
    let high_hubs = st
        .findings
        .iter()
        .filter(|f| f.status == "OPEN" && f.category == "arch_coupling_hub")
        .count();
    let consistency = crate::deep_arch_heal::audit_arch_invariants_mus(
        st.arch_health,
        st.cycles_detected,
        st.open_p0,
        st.monolith_files,
        st.dup_fn_groups,
        high_hubs,
    );
    let items: Vec<crate::deep_arch_heal::ArchDebtItem> = st
        .findings
        .iter()
        .filter(|f| f.status == "OPEN")
        .map(|f| crate::deep_arch_heal::ArchDebtItem {
            id: f.id.clone(),
            priority_rank: prio_rank(&f.priority),
            impact_roi: f.impact_roi,
            category_weight: match f.category.as_str() {
                "arch_dep_cycle" => 1.0,
                "arch_monolith_split" => 0.85,
                "arch_hot_alloc" => 0.80,
                "arch_dup_boilerplate" => 0.72,
                _ => 0.55,
            },
            seen_count: f.seen_count,
            target: f.target.clone(),
        })
        .collect();
    let mut stream = stackc::deep_entropy_stream::DeepEntropyStream::from_hw_lhl("arch_self_heal");
    let ranked_debt = crate::deep_arch_heal::rank_arch_debt_pareto(&items, &mut stream);
    let (top_affected_modules, top_test_filters) = ranked_debt
        .first()
        .map(|top| compute_affected_modules(workspace, &top.target))
        .unwrap_or_default();
    let rcpt = stream.receipt();
    ArchHealAssessment {
        consistency,
        ranked_debt,
        top_affected_modules,
        top_test_filters,
        seed_hex: rcpt.seed_hex,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_line_braces_ignores_multiline_raw_strings() {
        let mut bc = false;
        let mut raw = None;
        let (o1, c1, s1) = strip_line_braces("let tpl = r#\"", &mut bc, &mut raw);
        assert_eq!((o1, c1, raw), (0, 0, Some(1)));
        assert!(!s1.contains("fake_dup"));
        let (o2, c2, s2) = strip_line_braces("pub fn fake_dup() { let x = 1; }", &mut bc, &mut raw);
        assert_eq!((o2, c2, raw), (0, 0, Some(1)));
        assert!(!s2.contains("fake_dup"));
        let (o3, c3, s3) = strip_line_braces("\"#; let ok = { 1 };", &mut bc, &mut raw);
        assert_eq!((o3, c3, raw), (1, 1, None));
        assert!(s3.contains("let ok"));
    }

    #[test]
    fn arch_compute_affected_modules_finds_reverse_dependents() {
        let raw_ws = Path::new(env!("CARGO_MANIFEST_DIR"));
        let ws = if raw_ws.join("src/deep_egraph.rs").is_file() {
            raw_ws
        } else {
            raw_ws.parent().and_then(Path::parent).unwrap_or(raw_ws)
        };
        let (mods, filters) = compute_affected_modules(ws, "src/deep_egraph.rs");
        assert!(mods.iter().any(|m| m == "deep_egraph"), "mods={:?}", mods);
        assert!(mods.iter().any(|m| m == "deep_neuro_foundry"), "mods={:?}", mods);
        assert!(!filters.is_empty(), "filters={:?}", filters);
    }

    #[test]
    fn single_line_cfg_test_does_not_swallow_following_code() {
        let tmp = std::env::temp_dir().join(format!("stackc_arch_cfgtest_{}.rs", std::process::id()));
        let sample = "#[cfg(test)]\nmod t {}\npub fn live_fn() { let a = 1; }\n";
        std::fs::write(&tmp, sample).expect("write");
        let pf = inspect_rust_file_arch(tmp.parent().expect("parent"), &tmp);
        let _ = std::fs::remove_file(&tmp);
        assert!(pf.is_some());
        assert!(pf.expect("pf").fn_count >= 1, "single-line #[cfg(test)] swallowed live_fn");
    }

    #[test]
    fn phase3_arch_self_heal_assessment_ranks_debt_and_mus() {
        let dir = std::env::temp_dir().join(format!("stackc_arch_p3_t_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let st = ArchAuditState {
            version: 1,
            updated_ts: now_secs(),
            ws_fp: "fp".into(),
            scans_total: 1,
            files_scanned: 10,
            arch_health: 20,
            open_p0: 1,
            open_p1: 1,
            open_p2: 0,
            upgraded_total: 0,
            cycles_detected: 1,
            dup_fn_groups: 25,
            monolith_files: 6,
            findings: vec![
                ArchUpgrade {
                    id: "u_p0".into(),
                    status: "OPEN".into(),
                    priority: "P0".into(),
                    category: "arch_dep_cycle".into(),
                    target: "src/foo.rs".into(),
                    metric: "cycle_len=2".into(),
                    impact_roi: 4.8,
                    blueprint: "break cycle".into(),
                    verify_oracle: "U:arch(graph)".into(),
                    first_ts: 1,
                    last_ts: 1,
                    seen_count: 1,
                },
                ArchUpgrade {
                    id: "u_p2".into(),
                    status: "OPEN".into(),
                    priority: "P2".into(),
                    category: "arch_dup_boilerplate".into(),
                    target: "src/bar.rs".into(),
                    metric: "copies=2".into(),
                    impact_roi: 2.2,
                    blueprint: "dedup".into(),
                    verify_oracle: "U:arch(dups)".into(),
                    first_ts: 1,
                    last_ts: 1,
                    seen_count: 8,
                },
            ],
            top_hubs: Vec::new(),
        };
        save_arch_audit_state(&dir, &st).expect("save");
        let a = run_arch_self_heal_assessment(&dir);
        assert!(!a.consistency.consistent);
        assert!(!a.consistency.mus_clauses.is_empty());
        assert_eq!(a.ranked_debt.first().map(|r| r.id.as_str()), Some("u_p0"));
        assert_eq!(a.seed_hex.len(), 64);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

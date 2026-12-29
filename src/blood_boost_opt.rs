//! BloodBooster v1.3.0 — Parallel `.blood` E-Graph Superoptimizer, Standby RAM Pre-Warmer
//! & Real LLVM/Clang/LLD A/B Compile + `llvm-objdump` Machine-Code Measure.
//!
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`.
//! Module `fan_out = 5`: `crate::blood_boost_core`, `crate::deep_egraph`, `crate::deep_egraph_opt`,
//! `crate::deep_hw`, `crate::rust_boost_opt`.

use std::cmp::Reverse;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::blood_boost_core::{
    active_rustc_bin, default_blood_cache_dir, json_escape, probe_blood_host, BLOOD_BOOSTER_VERSION,
};
use crate::deep_egraph::{eg_parse_expr, egraph_saturate_and_extract, EgCostModel};
use crate::deep_egraph_opt::eg_verify_certified;
use crate::deep_hw::prefetch_file_standby_win32;
use crate::rust_boost_opt::{
    count_disasm_insns, find_fastmod_candidates, normalize_expr_for_egraph,
    strip_c_like_comments_and_strings, DisasmStats, FastModCandidate, RustOptHit,
};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Debug, Default)]
pub struct BloodOptReport {
    pub path: String,
    pub cost_model: String,
    pub lines_scanned: usize,
    pub candidates_checked: usize,
    pub hits: Vec<RustOptHit>,
    pub fastmod_candidates: Vec<FastModCandidate>,
}

fn has_arith_op(s: &str) -> bool {
    s.contains('+') || s.contains('-') || s.contains('*') || s.contains('/')
        || s.contains('&') || s.contains('|') || s.contains('^')
        || s.contains("<<") || s.contains(">>")
}

fn extract_single_line_fn_body(line: &str) -> Option<&str> {
    let r = line.rfind('}')?;
    let bytes = line.as_bytes();
    let mut depth = 0i32;
    let mut i = r;
    loop {
        match bytes[i] {
            b'}' => depth += 1,
            b'{' => {
                depth -= 1;
                if depth == 0 {
                    return if r > i + 1 { Some(&line[i + 1..r]) } else { None };
                }
            }
            _ => {}
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
    None
}

fn extract_blood_expr(line: &str) -> Option<&str> {
    let t = line.trim();
    for skip in [
        "import ", "package ", "workspace ", "fn ", "pub fn ", "struct ", "enum ",
        "effect ", "handler ", "service ", "needs ", "fails ", "provide ", "type ",
        "if ", "else if ", "while ", "for ", "match ", "@derive", "@",
    ] {
        if t.starts_with(skip) {
            return None;
        }
    }
    if t.contains("==") || t.contains("!=") || t.contains("&&") || t.contains("||")
        || t.contains("->") || t.contains("=>") || t.contains("+=") || t.contains("-=")
        || t.contains("*=") || t.contains("/=") || t.contains("%=")
    {
        return None;
    }
    let rhs = if let Some(r) = t.strip_prefix("return ") {
        r
    } else if let Some(pos) = t.find(":=") {
        &t[pos + 2..]
    } else if let Some(pos) = t.find('=') {
        let prev = pos.checked_sub(1).and_then(|p| t.as_bytes().get(p)).copied();
        let next = t.as_bytes().get(pos + 1).copied();
        if matches!(prev, Some(b'<') | Some(b'>') | Some(b'=') | Some(b'!')) || next == Some(b'=') {
            return None;
        }
        &t[pos + 1..]
    } else {
        t
    };
    let expr = rhs.trim().trim_end_matches(';').trim();
    if expr.len() < 5 || expr.len() > 140 || expr.contains('{') || expr.contains('}') || !has_arith_op(expr) {
        return None;
    }
    Some(expr)
}

/// Scans a `.blood`/`.bl` source file for certified E-Graph simplifications and `FastModU32` hints.
/// Supports both multi-line code and single-line `fn f(...) { stmt1; stmt2; }` declarations.
pub fn opt_blood_source_file(path: &Path, cost_mode: &str) -> Result<BloodOptReport, String> {
    let src_raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let src = src_raw.strip_prefix('\u{feff}').unwrap_or(&src_raw);
    let model = match cost_mode.to_ascii_lowercase().as_str() {
        "latency" | "lat" => EgCostModel::Latency,
        "size" | "codesize" => EgCostModel::CodeSize,
        _ => EgCostModel::Fma,
    };
    let cleaned = strip_c_like_comments_and_strings(src);
    let mut rep = BloodOptReport {
        path: path.to_string_lossy().to_string(),
        cost_model: model.eg_model_name().to_string(),
        lines_scanned: src.lines().count(),
        ..Default::default()
    };
    type EGraphMemoEntry = Option<(String, u32, u32, f32, String)>;
    let mut memo: std::collections::HashMap<String, EGraphMemoEntry> =
        std::collections::HashMap::new();
    for (line_no, line) in &cleaned {
        rep.fastmod_candidates.extend(find_fastmod_candidates(*line_no, line));
        let tline = line.trim();
        let is_single_fn = (tline.starts_with("fn ")
            || tline.starts_with("pub fn ")
            || tline.starts_with("async fn ")
            || tline.starts_with("pub async fn "))
            && tline.contains('{')
            && tline.contains('}');
        let stmts: Vec<&str> = if is_single_fn {
            if let Some(body) = extract_single_line_fn_body(tline) {
                body.split(';').collect()
            } else {
                tline.split(';').collect()
            }
        } else {
            tline.split(';').collect()
        };
        for st in stmts {
            let Some(raw) = extract_blood_expr(st) else { continue };
            let norm = normalize_expr_for_egraph(raw);
            let cached = if let Some(hit) = memo.get(&norm) {
                rep.candidates_checked += 1;
                hit.clone()
            } else {
                let Ok(orig_ast) = eg_parse_expr(&norm) else {
                    continue;
                };
                rep.candidates_checked += 1;
                let entry = match egraph_saturate_and_extract(&norm, model, 8) {
                    Ok(eg) if eg.cost_after < eg.cost_before && eg.opt_expr != eg.orig_expr => {
                        match eg_parse_expr(&eg.opt_expr) {
                            Ok(opt_ast) => {
                                let (cert_method, cert_ok) = eg_verify_certified(&orig_ast, &opt_ast);
                                if cert_ok {
                                    Some((
                                        eg.opt_expr,
                                        eg.cost_before,
                                        eg.cost_after,
                                        eg.saved_pct,
                                        cert_method.to_string(),
                                    ))
                                } else {
                                    None
                                }
                            }
                            Err(_) => None,
                        }
                    }
                    _ => None,
                };
                memo.insert(norm.clone(), entry.clone());
                entry
            };
            if let Some((opt_expr, cb, ca, pct, cert_method)) = cached {
                rep.hits.push(RustOptHit {
                    line: *line_no,
                    orig_expr: norm,
                    opt_expr,
                    cost_before: cb,
                    cost_after: ca,
                    saved_pct: pct,
                    cert_method,
                });
            }
        }
    }
    Ok(rep)
}

fn collect_blood_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 32 { return; }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for ent in rd.flatten() {
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_symlink() { continue; }
        let p = ent.path();
        let name = p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        if ft.is_dir() {
            if matches!(name.as_str(), ".git" | "target" | "build" | "node_modules" | ".blood" | "vendor") {
                continue;
            }
            collect_blood_files(&p, depth + 1, out);
        } else if ft.is_file() && matches!(p.extension().and_then(|e| e.to_str()), Some("blood") | Some("bl")) {
            out.push(p);
        }
    }
}

pub fn opt_blood_path(path: &Path, cost_mode: &str) -> Result<Vec<BloodOptReport>, String> {
    if path.is_file() {
        return Ok(vec![opt_blood_source_file(path, cost_mode)?]);
    }
    if !path.is_dir() {
        return Err(format!("Path not found: {}", path.display()));
    }
    let mut files = Vec::new();
    collect_blood_files(path, 0, &mut files);
    files.sort();
    if files.len() < 4 {
        return Ok(files.into_iter().filter_map(|f| opt_blood_source_file(&f, cost_mode).ok()).collect());
    }
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8).min(files.len());
    let next = AtomicUsize::new(0);
    let bag: Mutex<Vec<(usize, BloodOptReport)>> = Mutex::new(Vec::with_capacity(files.len()));
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= files.len() { break; }
                if let Ok(r) = opt_blood_source_file(&files[i], cost_mode) {
                    if let Ok(mut g) = bag.lock() { g.push((i, r)); }
                }
            });
        }
    });
    let mut ord = bag.into_inner().unwrap_or_default();
    ord.sort_by_key(|(i, _)| *i);
    Ok(ord.into_iter().map(|(_, r)| r).collect())
}

pub fn format_opt_blood_batch_report(reports: &[BloodOptReport]) -> String {
    let lines: usize = reports.iter().map(|r| r.lines_scanned).sum();
    let wins: usize = reports.iter().map(|r| r.hits.len()).sum();
    let fms: usize = reports.iter().map(|r| r.fastmod_candidates.len()).sum();
    let mut s = format!("=== BloodBooster v{BLOOD_BOOSTER_VERSION} E-Graph .blood Scan ===\nFiles: {} | lines={lines} | certified_wins={wins} | fastmod_hits={fms}\n", reports.len());
    for r in reports {
        for h in &r.hits {
            let _ = writeln!(s, "  [EGRAPH] {}:L{}: {} ==> {} (cost {} -> {}, -{:.1}%, {})", r.path, h.line, h.orig_expr, h.opt_expr, h.cost_before, h.cost_after, h.saved_pct, h.cert_method);
        }
        for fm in r.fastmod_candidates.iter().take(16) {
            let _ = writeln!(s, "  [FASTMOD] {}:L{}: `% {}` -> bb_fastmod_u32_init({})", r.path, fm.line, fm.divisor, fm.divisor);
        }
    }
    s
}

pub fn format_opt_blood_batch_json(reports: &[BloodOptReport]) -> String {
    let mut arr = String::new();
    for (ri, r) in reports.iter().enumerate() {
        if ri > 0 { arr.push(','); }
        let mut hs = String::new();
        for (hi, h) in r.hits.iter().enumerate() {
            if hi > 0 { hs.push(','); }
            let _ = write!(hs, "{{\"line\":{},\"orig\":\"{}\",\"opt\":\"{}\",\"cost_before\":{},\"cost_after\":{},\"saved_pct\":{:.2},\"cert\":\"{}\"}}", h.line, json_escape(&h.orig_expr), json_escape(&h.opt_expr), h.cost_before, h.cost_after, h.saved_pct, json_escape(&h.cert_method));
        }
        let mut fms = String::new();
        for (fi, fm) in r.fastmod_candidates.iter().enumerate() {
            if fi > 0 { fms.push(','); }
            let _ = write!(fms, "{{\"line\":{},\"divisor\":{},\"snippet\":\"{}\"}}", fm.line, fm.divisor, json_escape(&fm.snippet));
        }
        let _ = write!(arr, "{{\"path\":\"{}\",\"cost_model\":\"{}\",\"lines_scanned\":{},\"candidates_checked\":{},\"hits\":[{}],\"fastmod_candidates\":[{}]}}", json_escape(&r.path), json_escape(&r.cost_model), r.lines_scanned, r.candidates_checked, hs, fms);
    }
    format!("{{\"version\":\"{}\",\"files_scanned\":{},\"reports\":[{}]}}\n", json_escape(BLOOD_BOOSTER_VERSION), reports.len(), arr)
}

#[derive(Clone, Debug, Default)]
pub struct BloodPrewarmReport {
    pub files_found: usize,
    pub files_warmed: usize,
    pub budget_mb: u64,
    pub warmed_mb: f64,
    pub prefetch_api_hits: usize,
    pub worker_threads: usize,
    pub elapsed_ms: f64,
    pub throughput_mb_s: f64,
}

fn push_if_file(out: &mut Vec<(u8, PathBuf, u64, SystemTime)>, tier: u8, p: PathBuf) {
    if let Ok(meta) = fs::metadata(&p) {
        if meta.is_file() && meta.len() > 0 {
            out.push((tier, p, meta.len(), meta.modified().unwrap_or(UNIX_EPOCH)));
        }
    }
}

fn collect_cache_files_recursive(
    dir: &Path,
    depth: usize,
    tier: u8,
    out: &mut Vec<(u8, PathBuf, u64, SystemTime)>,
) {
    if depth > 6 || out.len() >= 2048 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for ent in rd.flatten() {
        if out.len() >= 2048 { break; }
        let Ok(ft) = ent.file_type() else { continue };
        if ft.is_symlink() { continue; }
        let p = ent.path();
        if ft.is_dir() {
            collect_cache_files_recursive(&p, depth + 1, tier, out);
        } else if ft.is_file() {
            push_if_file(out, tier, p);
        }
    }
}

pub fn prewarm_blood_toolchain_and_cache(project_dir: &Path, budget_mb: u64) -> BloodPrewarmReport {
    let budget_mb = budget_mb.clamp(16, 4096);
    let budget_bytes = budget_mb * 1024 * 1024;
    let a = probe_blood_host();
    let mut found: Vec<(u8, PathBuf, u64, SystemTime)> = Vec::new();
    for p in [&a.blood_path, &a.bloodc_path, &a.clang_path, &a.lld_path, &a.wasm_ld_path] {
        if !p.is_empty() { push_if_file(&mut found, 0, PathBuf::from(p)); }
    }
    if let Some(clang_bin) = Path::new(&a.clang_path).parent() {
        if !a.clang_path.is_empty() {
            if let Ok(rd) = fs::read_dir(clang_bin) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    let n = p.file_name().map(|x| x.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
                    if n.starts_with("libclang") || n.starts_with("libllvm") || (n.contains("llvm") && n.ends_with(".dll")) {
                        push_if_file(&mut found, 0, p);
                    }
                }
            }
        }
    }
    if cfg!(windows) && a.vs.vs_found && !a.vs.vs_path.is_empty() && !a.vs.msvc_toolset_version.is_empty() {
        let crt = PathBuf::from(&a.vs.vs_path)
            .join("VC/Tools/MSVC")
            .join(&a.vs.msvc_toolset_version)
            .join("lib/x64");
        for lib in ["libcmt.lib", "vcruntime.lib", "msvcrt.lib"] {
            push_if_file(&mut found, 0, crt.join(lib));
        }
    }
    if cfg!(windows) && !a.vs.win_sdk_version.is_empty() {
        let kits = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\Lib").join(&a.vs.win_sdk_version);
        push_if_file(&mut found, 0, kits.join("um/x64/kernel32.lib"));
        push_if_file(&mut found, 0, kits.join("ucrt/x64/ucrt.lib"));
        push_if_file(&mut found, 0, kits.join("ucrt/x64/libucrt.lib"));
    }
    for dir in [default_blood_cache_dir(), project_dir.join(".blood"), project_dir.join("build")] {
        collect_cache_files_recursive(&dir, 0, 1, &mut found);
    }
    found.sort_by_key(|x| (x.0, Reverse(x.3)));
    let mut seen = std::collections::HashSet::new();
    let mut items = Vec::new();
    let mut total = 0u64;
    for (_, p, sz, _) in found {
        let key = p.to_string_lossy().to_ascii_lowercase();
        if !seen.insert(key) {
            continue;
        }
        if total >= budget_bytes { break; }
        let take = sz.min(budget_bytes - total);
        total = total.saturating_add(take);
        items.push((p, take));
    }
    let workers = 6usize.min(items.len().max(1));
    let idx = AtomicUsize::new(0);
    let warmed = AtomicUsize::new(0);
    let bytes = AtomicU64::new(0);
    let hits = AtomicUsize::new(0);
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| loop {
                let i = idx.fetch_add(1, Ordering::Relaxed);
                if i >= items.len() { break; }
                let (ref p, cap) = items[i];
                #[cfg(windows)]
                if let Some((b, h)) = prefetch_file_standby_win32(p, cap) {
                    warmed.fetch_add(1, Ordering::Relaxed);
                    bytes.fetch_add(b, Ordering::Relaxed);
                    if h { hits.fetch_add(1, Ordering::Relaxed); }
                }
                #[cfg(not(windows))]
                if let Ok(buf) = fs::read(p) {
                    warmed.fetch_add(1, Ordering::Relaxed);
                    bytes.fetch_add((buf.len() as u64).min(cap), Ordering::Relaxed);
                }
            });
        }
    });
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.01);
    let warmed_mb = (bytes.load(Ordering::Relaxed) as f64) / (1024.0 * 1024.0);
    BloodPrewarmReport {
        files_found: items.len(),
        files_warmed: warmed.load(Ordering::Relaxed),
        budget_mb,
        warmed_mb,
        prefetch_api_hits: hits.load(Ordering::Relaxed),
        worker_threads: workers,
        elapsed_ms,
        throughput_mb_s: warmed_mb / (elapsed_ms / 1000.0),
    }
}

pub fn format_blood_prewarm_report(r: &BloodPrewarmReport) -> String {
    format!(
        "=== BloodBooster v{BLOOD_BOOSTER_VERSION} Standby RAM Pre-Warmer (QD={}) ===\nFiles warmed: {} / {} (budget={} MiB)\nLoaded: {:.2} MiB in {:.2} ms ({:.1} MiB/s) | PrefetchVM hits={}\n",
        r.worker_threads, r.files_warmed, r.files_found, r.budget_mb, r.warmed_mb, r.elapsed_ms, r.throughput_mb_s, r.prefetch_api_hits
    )
}

pub fn format_blood_prewarm_json(r: &BloodPrewarmReport) -> String {
    format!(
        "{{\"version\":\"{}\",\"files_found\":{},\"files_warmed\":{},\"budget_mb\":{},\"warmed_mb\":{:.2},\"prefetch_api_hits\":{},\"worker_threads\":{},\"elapsed_ms\":{:.2},\"throughput_mb_s\":{:.2}}}\n",
        json_escape(BLOOD_BOOSTER_VERSION), r.files_found, r.files_warmed, r.budget_mb, r.warmed_mb, r.prefetch_api_hits, r.worker_threads, r.elapsed_ms, r.throughput_mb_s
    )
}

#[derive(Clone, Debug, Default)]
pub struct BloodMeasureReport {
    pub backend: String,
    pub host_triple: String,
    pub generic_ms: u128,
    pub tuned_ms: u128,
    pub generic_bytes: u64,
    pub tuned_bytes: u64,
    pub objdump_available: bool,
    pub generic_disasm: DisasmStats,
    pub tuned_disasm: DisasmStats,
    pub note: String,
}

const PROBE_C: &str = r#"
#include <stdint.h>
#if defined(__BMI2__) && (defined(_M_X64) || defined(__x86_64__))
#include <immintrin.h>
#endif
void bb_fma(const float* restrict a, const float* restrict b, const float* restrict c, float* restrict o, int n) {
    for (int i = 0; i < n; ++i) o[i] = a[i] * b[i] + c[i];
}
uint32_t bb_fastmod(uint32_t n) {
    const uint32_t d = 65521u;
    const uint64_t m = (UINT64_MAX / d) + 1u;
#if defined(__SIZEOF_INT128__)
    return (uint32_t)((((unsigned __int128)(m * n)) * d) >> 64);
#else
    return n % d;
#endif
}
uint32_t bb_stdmod(uint32_t n, uint32_t d) { return n % d; }
uint64_t bb_morton(uint32_t x, uint32_t y) {
#if defined(__BMI2__) && (defined(_M_X64) || defined(__x86_64__))
    return _pdep_u64((uint64_t)x, 0x5555555555555555ull) | _pdep_u64((uint64_t)y, 0xAAAAAAAAAAAAAAAAull);
#else
    uint64_t a = x, b = y;
    a = (a | (a << 16)) & 0x0000FFFF0000FFFFull; a = (a | (a << 8)) & 0x00FF00FF00FF00FFull;
    a = (a | (a << 4)) & 0x0F0F0F0F0F0F0F0Full; a = (a | (a << 2)) & 0x3333333333333333ull;
    a = (a | (a << 1)) & 0x5555555555555555ull;
    b = (b | (b << 16)) & 0x0000FFFF0000FFFFull; b = (b | (b << 8)) & 0x00FF00FF00FF00FFull;
    b = (b | (b << 4)) & 0x0F0F0F0F0F0F0F0Full; b = (b | (b << 2)) & 0x3333333333333333ull;
    b = (b | (b << 1)) & 0x5555555555555555ull;
    return a | (b << 1);
#endif
}
"#;

const PROBE_RS: &str = r#"
#[no_mangle] pub extern "C" fn rb_fma_kernel(a: *const f32, b: *const f32, c: *const f32, o: *mut f32, n: usize) {
    unsafe { for i in 0..n { *o.add(i) = (*a.add(i)).mul_add(*b.add(i), *c.add(i)); } }
}
#[no_mangle] pub extern "C" fn rb_fastmod_kernel(n: u32) -> u32 {
    const D: u32 = 65521; const M: u64 = (u64::MAX / (D as u64)).wrapping_add(1);
    (((M.wrapping_mul(n as u64) as u128) * (D as u128)) >> 64) as u32
}
#[no_mangle] pub extern "C" fn rb_stdmod_kernel(n: u32, d: u32) -> u32 { n % d }
#[no_mangle] pub extern "C" fn rb_morton_kernel(x: u32, y: u32) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    unsafe {
        return core::arch::x86_64::_pdep_u64(x as u64, 0x5555_5555_5555_5555)
            | core::arch::x86_64::_pdep_u64(y as u64, 0xAAAA_AAAA_AAAA_AAAA);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        let mut a = x as u64;
        a = (a | (a << 16)) & 0x0000_FFFF_0000_FFFF; a = (a | (a << 8)) & 0x00FF_00FF_00FF_00FF;
        a = (a | (a << 4)) & 0x0F0F_0F0F_0F0F_0F0F; a = (a | (a << 2)) & 0x3333_3333_3333_3333;
        let a = (a | (a << 1)) & 0x5555_5555_5555_5555;
        let mut b = y as u64;
        b = (b | (b << 16)) & 0x0000_FFFF_0000_FFFF; b = (b | (b << 8)) & 0x00FF_00FF_00FF_00FF;
        b = (b | (b << 4)) & 0x0F0F_0F0F_0F0F_0F0F; b = (b | (b << 2)) & 0x3333_3333_3333_3333;
        let b = (b | (b << 1)) & 0x5555_5555_5555_5555;
        a | (b << 1)
    }
}
"#;

fn run_timed(bin: &str, args: &[String]) -> Option<u128> {
    let t0 = Instant::now();
    let mut cmd = Command::new(bin);
    cmd.args(args);
    #[cfg(windows)]
    { use std::os::windows::process::CommandExt; cmd.creation_flags(CREATE_NO_WINDOW); }
    let out = cmd.output().ok()?;
    if out.status.success() { Some(t0.elapsed().as_millis().max(1)) } else { None }
}

fn measure_median_timed(bin: &str, args: &[String]) -> Option<u128> {
    run_timed(bin, args)?;
    let mut ts = Vec::with_capacity(3);
    for _ in 0..3 {
        ts.push(run_timed(bin, args)?);
    }
    ts.sort_unstable();
    Some(ts[1])
}

pub fn measure_blood_ab(_project_dir: &Path) -> Result<BloodMeasureReport, String> {
    let a = probe_blood_host();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("bb_measure_{}_{}", std::process::id(), stamp));
    fs::create_dir_all(&dir).map_err(|e| format!("create temp dir: {e}"))?;
    let obj_ext = if cfg!(windows) { "obj" } else { "o" };
    let obj_b = dir.join(format!("base.{obj_ext}"));
    let obj_t = dir.join(format!("tuned.{obj_ext}"));
    let (base_cpu, tuned_cpu) = if a.host_triple.starts_with("x86_64") {
        ("x86-64", if a.recommended_blood_cpu == "generic" { "x86-64" } else { "x86-64-v3" })
    } else {
        ("generic", "native")
    };
    let mut rep = BloodMeasureReport {
        host_triple: a.host_triple.clone(),
        objdump_available: a.llvm_objdump_present,
        ..Default::default()
    };

    let mut used_clang = false;
    if a.clang_present {
        let src = dir.join("probe.c");
        fs::write(&src, PROBE_C).map_err(|e| format!("write probe.c: {e}"))?;
        let ba = vec!["-O3".to_string(), format!("-march={base_cpu}"), "-c".to_string(), "-o".to_string(), obj_b.to_string_lossy().to_string(), src.to_string_lossy().to_string()];
        let ta = vec!["-O3".to_string(), format!("-march={tuned_cpu}"), "-c".to_string(), "-o".to_string(), obj_t.to_string_lossy().to_string(), src.to_string_lossy().to_string()];
        if let (Some(bm), Some(tm)) = (measure_median_timed(&a.clang_path, &ba), measure_median_timed(&a.clang_path, &ta)) {
            rep.backend = "clang".to_string();
            rep.generic_ms = bm;
            rep.tuned_ms = tm;
            used_clang = true;
        }
    }
    if !used_clang {
        let rustc = active_rustc_bin();
        rep.backend = "llvm-rustc-fallback".to_string();
        rep.note = "clang unavailable; measured LLVM codegen via active rustc".to_string();
        let src = dir.join("probe.rs");
        fs::write(&src, PROBE_RS).map_err(|e| format!("write probe.rs: {e}"))?;
        let ba = vec!["--edition=2021".to_string(), "--crate-type=lib".to_string(), "-C".to_string(), "opt-level=3".to_string(), "-C".to_string(), format!("target-cpu={base_cpu}"), "--emit=obj".to_string(), "-o".to_string(), obj_b.to_string_lossy().to_string(), src.to_string_lossy().to_string()];
        let ta = vec!["--edition=2021".to_string(), "--crate-type=lib".to_string(), "-C".to_string(), "opt-level=3".to_string(), "-C".to_string(), format!("target-cpu={tuned_cpu}"), "--emit=obj".to_string(), "-o".to_string(), obj_t.to_string_lossy().to_string(), src.to_string_lossy().to_string()];
        rep.generic_ms = measure_median_timed(&rustc, &ba).unwrap_or(0);
        rep.tuned_ms = measure_median_timed(&rustc, &ta).unwrap_or(0);
    }
    rep.generic_bytes = fs::metadata(&obj_b).map(|m| m.len()).unwrap_or(0);
    rep.tuned_bytes = fs::metadata(&obj_t).map(|m| m.len()).unwrap_or(0);
    if a.llvm_objdump_present {
        let od = PathBuf::from(&a.llvm_objdump_path);
        rep.generic_disasm = count_disasm_insns(&od, &obj_b, base_cpu);
        rep.tuned_disasm = count_disasm_insns(&od, &obj_t, tuned_cpu);
    }
    let _ = fs::remove_dir_all(&dir);
    Ok(rep)
}

pub fn format_blood_measure_report(r: &BloodMeasureReport) -> String {
    format!(
        "=== BloodBooster v{BLOOD_BOOSTER_VERSION} A/B LLVM Measure ({}) ===\nHost: {}\nCompile: base={} ms ({} B) | tuned={} ms ({} B)\nDisasm [{}]: insns={} fma={} avx={} bmi2={} div={} (fastmod={} vs stdmod={})\nDisasm [{}]: insns={} fma={} avx={} bmi2={} div={} (fastmod={} vs stdmod={})\n",
        r.backend, r.host_triple, r.generic_ms, r.generic_bytes, r.tuned_ms, r.tuned_bytes,
        r.generic_disasm.label, r.generic_disasm.total_insns, r.generic_disasm.fma_insns, r.generic_disasm.avx_insns, r.generic_disasm.bmi2_insns, r.generic_disasm.div_insns, r.generic_disasm.fastmod_div_insns, r.generic_disasm.stdmod_div_insns,
        r.tuned_disasm.label, r.tuned_disasm.total_insns, r.tuned_disasm.fma_insns, r.tuned_disasm.avx_insns, r.tuned_disasm.bmi2_insns, r.tuned_disasm.div_insns, r.tuned_disasm.fastmod_div_insns, r.tuned_disasm.stdmod_div_insns
    )
}

fn ds_json(d: &DisasmStats) -> String {
    format!("{{\"label\":\"{}\",\"total_insns\":{},\"fma_insns\":{},\"avx_insns\":{},\"bmi2_insns\":{},\"div_insns\":{},\"fastmod_div_insns\":{},\"stdmod_div_insns\":{}}}", json_escape(&d.label), d.total_insns, d.fma_insns, d.avx_insns, d.bmi2_insns, d.div_insns, d.fastmod_div_insns, d.stdmod_div_insns)
}

pub fn format_blood_measure_json(r: &BloodMeasureReport) -> String {
    format!(
        "{{\"version\":\"{}\",\"backend\":\"{}\",\"host_triple\":\"{}\",\"generic_ms\":{},\"tuned_ms\":{},\"generic_bytes\":{},\"tuned_bytes\":{},\"objdump_available\":{},\"generic_disasm\":{},\"tuned_disasm\":{},\"note\":\"{}\"}}\n",
        json_escape(BLOOD_BOOSTER_VERSION), json_escape(&r.backend), json_escape(&r.host_triple),
        r.generic_ms, r.tuned_ms, r.generic_bytes, r.tuned_bytes, r.objdump_available,
        ds_json(&r.generic_disasm), ds_json(&r.tuned_disasm), json_escape(&r.note)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_blood_finds_egraph_and_fastmod_ignoring_decls_and_strings() {
        let p = std::env::temp_dir().join(format!("bb_opt_ut_{}.blood", std::process::id()));
        let src = r#"
@derive(Eq, Show)
effect Fs { read: fn(String) -> String }
fn demo(x: u32, y: f32) -> u32 needs { Fs } {
    let s = "
    let bad = ((x * 1) + 0) + ((x * 1) + 0);
    let bad_mod = x % 17;
    ";
    let _f = y % 3.5;
    let a = ((x * 1) + 0) + ((x * 1) + 0);
    return a % 65521;
}
"#;
        fs::write(&p, src).expect("write");
        let rep = opt_blood_source_file(&p, "fma").expect("scan");
        let _ = fs::remove_file(&p);
        assert!(!rep.hits.is_empty(), "expected egraph win");
        let divs: Vec<u32> = rep.fastmod_candidates.iter().map(|c| c.divisor).collect();
        assert_eq!(divs, vec![65521], "unexpected divs: {divs:?}");
    }

    #[test]
    fn opt_blood_parallel_dir_and_json_work() {
        let d = std::env::temp_dir().join(format!("bb_opt_dir_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).expect("mkdir");
        for i in 0..5 {
            fs::write(d.join(format!("m{i}.blood")), format!("fn f(n: u32) -> u32 {{ return n % {}; }}\n", 3 + i * 2)).expect("w");
        }
        let reps = opt_blood_path(&d, "fma").expect("dir");
        let _ = fs::remove_dir_all(&d);
        assert_eq!(reps.len(), 5);
        let j = format_opt_blood_batch_json(&reps);
        assert!(j.starts_with('{') && j.contains("\"files_scanned\":5"));
    }

    #[test]
    fn opt_blood_handles_single_line_fn_and_nested_cache_prewarm() {
        let p = std::env::temp_dir().join(format!("bb_opt_sl_{}.blood", std::process::id()));
        fs::write(&p, "fn f(x: u32) -> u32 { let a = ((x * 1) + 0) + ((x * 1) + 0); return a % 65521; }\n").expect("w");
        let rep = opt_blood_source_file(&p, "fma").expect("scan");
        let _ = fs::remove_file(&p);
        assert_eq!(rep.hits.len(), 1, "expected single-line fn egraph win, got {:?}", rep.hits);
        assert_eq!(rep.fastmod_candidates.len(), 1);

        let p_needs = std::env::temp_dir().join(format!("bb_opt_needs_{}.blood", std::process::id()));
        fs::write(&p_needs, "\u{feff}fn demo(x: u32) -> u32 needs { Fs } { let a = ((x * 1) + 0) + ((x * 1) + 0); return a % 65521; }\n").expect("w");
        let rep_n = opt_blood_source_file(&p_needs, "fma").expect("scan needs");
        let _ = fs::remove_file(&p_needs);
        assert_eq!(rep_n.hits.len(), 1, "expected egraph win inside BOM + single-line needs fn, got {:?}", rep_n.hits);
        assert_eq!(rep_n.fastmod_candidates.len(), 1);

        let p_const = std::env::temp_dir().join(format!("bb_opt_const_{}.blood", std::process::id()));
        fs::write(&p_const, "const MASK: u32 = ((x * 1) + 0) + ((x * 1) + 0);\n").expect("w");
        let rep_c = opt_blood_source_file(&p_const, "fma").expect("scan const");
        let _ = fs::remove_file(&p_const);
        assert_eq!(rep_c.hits.len(), 1, "expected egraph win in const expr, got {:?}", rep_c.hits);

        let p_multi = std::env::temp_dir().join(format!("bb_opt_multi_{}.blood", std::process::id()));
        fs::write(&p_multi, "let a = ((x * 1) + 0) + ((x * 1) + 0); let b = ((x * 1) + 0) + ((x * 1) + 0);\nasync fn run_it(x: u32) -> u32 { return ((x * 1) + 0) + ((x * 1) + 0); }\n").expect("w");
        let rep_m = opt_blood_source_file(&p_multi, "fma").expect("scan multi");
        let _ = fs::remove_file(&p_multi);
        assert_eq!(rep_m.hits.len(), 3, "expected 3 memoized egraph hits across multi-stmt + async fn, got {:?}", rep_m.hits);

        let d = std::env::temp_dir().join(format!("bb_pw_nest_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(d.join(".blood/shards/a")).expect("mkdir");
        fs::write(d.join(".blood/shards/a/obj.bin"), vec![1u8; 4096]).expect("write");
        let mut found = Vec::new();
        collect_cache_files_recursive(&d.join(".blood"), 0, 1, &mut found);
        let _ = fs::remove_dir_all(&d);
        assert_eq!(found.len(), 1);
    }
}

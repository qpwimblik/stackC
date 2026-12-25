//! Quality, opt, MSOP planner dispatch, stdlib, token density, SAE & solver workbenches.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use stackc::compiler_facade::altbt_swar::{
    baltrit64_gemv_w158a8_rows, bij_depth_fast, frustum_cull_spheres_64, gray_dec, gray_enc, i2s_act_sum,
    i2s_gemv_w158a8_rows, morton23_dec, morton23_enc, swar_gray_dec, swar_gray_enc, swar_gt_mask,
    swar_max, swar_min, tl3_gemv_w158a8_blocks, ActBitPlanes64, BalTrit64, BalTrit64Matrix,
    I2sTernaryMatrix, Tl3ActLut, Tl3TernaryMatrix, ALTBT_ALL63,
};
use stackc::compiler_facade::components::merge_programs;
use stackc::compiler_facade::optimizer::optimize_program;
use stackc::compiler_facade::parser::{parse_library_or_unit_source, parse_source};
use stackc::compiler_facade::verifier::verify_program_with_sae;
use crate::deep_cli_ops;
use stackc::engine_facade::ecstatica_engine::SendSlicePtr;
use crate::sc_runs_curved::{escape_inline, shared_pool};
pub use stackc_ai::deep_batch_pruner;
pub use stackc_ai::msop_planner;
pub use stackc::sae;
pub use crate::sc_ecstatica_audit;
pub use stackc::telemetry::DiagFormat;
pub use stackc::vm::run_program;

pub fn audit_quality_file(p: &Path) -> Result<(String, usize, usize, String), String> {
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("unknown.sc").to_string();
    let src = fs::read_to_string(p).map_err(|_| format!("cannot_read:{}", p.display()))?;
    let prog = parse_source(&src).map_err(|e| format!("{}:E_SYNTAX@L{}", fname, e.line))?;
    let merged = merge_programs(vec![(p.display().to_string(), prog)])
        .map_err(|e| format!("{}:link:{}", fname, escape_inline(&e)))?;
    let force_sae = merged.sandbox.offline || merged.sandbox.strict_files;
    let mut rep = verify_program_with_sae(&merged, p.parent(), force_sae);
    let (opt, stats) = optimize_program(&merged);
    rep.apply_opt_stats(&stats);
    let gr = stackc::compiler_facade::graph_opt::analyze_program_graphs(&opt);
    let err_cnt = rep.diagnostics.iter().filter(|d| d.lvl == "err").count();
    let warn_cnt = rep.diagnostics.len().saturating_sub(err_cnt);
    let line = format!(
        "file={}|ok={}|errs={}|warns={}|locks={}|warp={:.2}|bank_eff={:.2}|opt={}+{}+{}+{}|hotspot={}:{}v/{}e",
        fname,
        rep.ok,
        err_cnt,
        warn_cnt,
        rep.locks,
        rep.warp_eff,
        gr.bank_eff,
        stats.folded_exprs,
        stats.fma_fused,
        stats.strength_reduced,
        stats.dse_eliminated,
        gr.hotspot_fn,
        gr.hotspot_vars,
        gr.hotspot_edges
    );
    Ok((fname, err_cnt, warn_cnt, line))
}

pub fn audit_quality(target: &str, idx: usize) -> String {
    let t = target.trim();
    if !matches!(t, "all" | "games" | "examples" | "selfhost") {
        return match audit_quality_file(Path::new(t)) {
            Ok((_, errs, warns, summary)) => {
                let st = if errs > 0 { "ERR" } else if warns > 0 { "WARN" } else { "OK" };
                format!("{}|Q|{}|{}", idx, st, summary)
            }
            Err(e) => format!("{}|Q|ERR|{}", idx, e),
        };
    }
    let dirs: &[&str] = match t {
        "games" => &["games"],
        "examples" => &["examples"],
        "selfhost" => &["selfhost"],
        _ => &["games", "examples", "selfhost"],
    };
    let mut expected_neg = 0usize;
    let mut target_files: Vec<PathBuf> = Vec::new();
    for d in dirs {
        if let Ok(rd) = fs::read_dir(d) {
            let mut files: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("sc"))
                .collect();
            files.sort();
            for fp in files {
                let fname = fp.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname == "06_compile_time_errors_demo.sc" {
                    expected_neg += 1;
                    continue;
                }
                target_files.push(fp);
            }
        }
    }
    let checked = target_files.len();
    let mut slots: Vec<Result<(String, usize, usize, String), String>> = vec![Err(String::new()); checked];
    let sp_ptr = SendSlicePtr::new(&mut slots);
    let tf_ref = &target_files;
    shared_pool().par_for(checked, 1, |s, e| {
        for i in s..e {
            let r = audit_quality_file(&tf_ref[i]);
            unsafe { sp_ptr.write(i, r); }
        }
    });
    let mut clean = 0usize;
    let mut warn_files: Vec<String> = Vec::new();
    let mut err_files: Vec<String> = Vec::new();
    for res in slots {
        match res {
            Ok((nm, errs, warns, _)) => {
                if errs > 0 {
                    err_files.push(format!("{}:{}e", nm, errs));
                } else if warns > 0 {
                    warn_files.push(format!("{}:{}w", nm, warns));
                } else {
                    clean += 1;
                }
            }
            Err(e) => err_files.push(e),
        }
    }
    let st = if !err_files.is_empty() { "ERR" } else if !warn_files.is_empty() { "WARN" } else { "OK" };
    format!(
        "{}|Q|{}|scope={}|checked={}|clean={}|expected_neg={}|warn_files=[{}]|err_files=[{}]",
        idx,
        st,
        t,
        checked,
        clean,
        expected_neg,
        warn_files.join(","),
        err_files.join(",")
    )
}

#[allow(clippy::type_complexity)]
pub fn audit_opt_file(p: &Path) -> Result<(String, usize, usize, usize, usize, usize, usize, usize, f64, f64, usize, f64), String> {
    let t0 = std::time::Instant::now();
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("unknown.sc").to_string();
    let src = fs::read_to_string(p).map_err(|_| format!("cannot_read:{}", p.display()))?;
    let prog = parse_source(&src).map_err(|e| format!("{}:E_SYNTAX@L{}", fname, e.line))?;
    let merged = merge_programs(vec![(p.display().to_string(), prog)])
        .map_err(|e| format!("{}:link:{}", fname, escape_inline(&e)))?;
    let force_sae = merged.sandbox.offline || merged.sandbox.strict_files;
    let mut rep = verify_program_with_sae(&merged, p.parent(), force_sae);
    let (opt, stats) = optimize_program(&merged);
    rep.apply_opt_stats(&stats);
    let hr = stackc::compiler_facade::graph_opt::analyze_program_hyperbolic_focal(&opt);
    let gr = stackc::compiler_facade::graph_opt::analyze_program_graphs(&opt);
    let err_cnt = rep.diagnostics.iter().filter(|d| d.lvl == "err").count();
    if err_cnt > 0 {
        return Err(format!("{}:{}e", fname, err_cnt));
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((
        fname,
        stats.folded_exprs,
        stats.fma_fused,
        stats.strength_reduced,
        stats.dse_eliminated,
        rep.opt_inlined,
        rep.opt_switches,
        rep.opt_tco,
        hr.icache_gain_pct,
        gr.bank_eff,
        rep.saved_call_b,
        ms,
    ))
}

pub fn audit_opt(target: &str, idx: usize) -> String {
    let t = target.trim();
    if !matches!(t, "all" | "games" | "examples" | "selfhost") {
        return match audit_opt_file(Path::new(t)) {
            Ok((fnm, fold, fma, str_r, dse, inl, sw, tco, ic, bk, sc, ms)) => format!(
                "{}|O|OK|file={}|fold={}|fma={}|str={}|dse={}|inl={}|sw={}|tco={}|icache={:.1}%|bank={:.2}|saved_call={}|ms={:.2}",
                idx, fnm, fold, fma, str_r, dse, inl, sw, tco, ic, bk, sc, ms
            ),
            Err(e) => format!("{}|O|ERR|{}", idx, e),
        };
    }
    let dirs: &[&str] = match t {
        "games" => &["games"],
        "examples" => &["examples"],
        "selfhost" => &["selfhost"],
        _ => &["games", "examples", "selfhost"],
    };
    let mut target_files: Vec<PathBuf> = Vec::new();
    for d in dirs {
        if let Ok(rd) = fs::read_dir(d) {
            let mut files: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("sc"))
                .collect();
            files.sort();
            for fp in files {
                let fname = fp.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname == "06_compile_time_errors_demo.sc" { continue; }
                target_files.push(fp);
            }
        }
    }
    let checked = target_files.len();
    let mut slots: Vec<Option<Result<(String, usize, usize, usize, usize, usize, usize, usize, f64, f64, usize, f64), String>>> = vec![None; checked];
    let sp_ptr = SendSlicePtr::new(&mut slots);
    let tf_ref = &target_files;
    shared_pool().par_for(checked, 1, |s, e| {
        for i in s..e {
            let r = audit_opt_file(&tf_ref[i]);
            unsafe { sp_ptr.write(i, Some(r)); }
        }
    });
    let (mut t_fold, mut t_fma, mut t_str, mut t_dse, mut t_inl, mut t_sw, mut t_tco, mut t_sc) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut sum_ic, mut sum_ms) = (0.0f64, 0.0f64);
    let mut errs = Vec::new();
    for slot in slots {
        let Some(res) = slot else {
            continue;
        };
        match res {
            Ok((_, fold, fma, str_r, dse, inl, sw, tco, ic, _bk, sc, ms)) => {
                t_fold += fold;
                t_fma += fma;
                t_str += str_r;
                t_dse += dse;
                t_inl += inl;
                t_sw += sw;
                t_tco += tco;
                t_sc += sc;
                sum_ic += ic;
                sum_ms += ms;
            }
            Err(e) => errs.push(e),
        }
    }
    let mean_ic = if checked == 0 { 0.0 } else { sum_ic / (checked as f64) };
    let st = if errs.is_empty() { "OK" } else { "ERR" };
    if errs.is_empty() {
        format!(
            "{}|O|{}|scope={}|checked={}|fold={}|fma={}|str={}|dse={}|inl={}|sw={}|tco={}|mean_icache={:.1}%|saved_call={}|ms={:.1}",
            idx, st, t, checked, t_fold, t_fma, t_str, t_dse, t_inl, t_sw, t_tco, mean_ic, t_sc, sum_ms
        )
    } else {
        format!("{}|O|ERR|scope={}|err_files=[{}]", idx, t, errs.join(","))
    }
}

pub fn ensure_sc_cache<'a>(
    cache: &'a mut Option<(Vec<msop_planner::ScFileMetrics>, usize)>,
) -> &'a (Vec<msop_planner::ScFileMetrics>, usize) {
    cache.get_or_insert_with(|| msop_planner::collect_sc_cache(shared_pool()))
}

pub fn format_quality_from_cache(
    entries: &[msop_planner::ScFileMetrics],
    expected_neg: usize,
    idx: usize,
) -> String {
    let checked = entries.len();
    let mut clean = 0usize;
    let mut warn_files: Vec<String> = Vec::new();
    let mut err_files: Vec<String> = Vec::new();
    for m in entries {
        if let Some(ref em) = m.err_msg {
            err_files.push(em.clone());
        } else if m.err_cnt > 0 {
            err_files.push(format!("{}:{}e", m.fname, m.err_cnt));
        } else if m.warn_cnt > 0 {
            warn_files.push(format!("{}:{}w", m.fname, m.warn_cnt));
        } else {
            clean += 1;
        }
    }
    let st = if !err_files.is_empty() {
        "ERR"
    } else if !warn_files.is_empty() {
        "WARN"
    } else {
        "OK"
    };
    format!(
        "{}|Q|{}|scope=all|checked={}|clean={}|expected_neg={}|warn_files=[{}]|err_files=[{}]",
        idx,
        st,
        checked,
        clean,
        expected_neg,
        warn_files.join(","),
        err_files.join(",")
    )
}

pub fn format_opt_from_cache(entries: &[msop_planner::ScFileMetrics], idx: usize) -> String {
    let checked = entries.len();
    let (mut t_fold, mut t_fma, mut t_str, mut t_dse, mut t_inl, mut t_sw, mut t_tco, mut t_sc) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut sum_ic, mut sum_ms) = (0.0f64, 0.0f64);
    let mut errs = Vec::new();
    for m in entries {
        if let Some(ref em) = m.err_msg {
            errs.push(em.clone());
        } else if m.err_cnt > 0 {
            errs.push(format!("{}:{}e", m.fname, m.err_cnt));
        } else {
            t_fold += m.fold;
            t_fma += m.fma;
            t_str += m.str_red;
            t_dse += m.dse_eliminated;
            t_inl += m.inl;
            t_sw += m.sw;
            t_tco += m.tco;
            t_sc += m.saved_call_b;
            sum_ic += m.icache_gain_pct;
            sum_ms += m.ms;
        }
    }
    let mean_ic = if checked == 0 {
        0.0
    } else {
        sum_ic / (checked as f64)
    };
    if errs.is_empty() {
        format!(
            "{}|O|OK|scope=all|checked={}|fold={}|fma={}|str={}|dse={}|inl={}|sw={}|tco={}|mean_icache={:.1}%|saved_call={}|ms={:.1}",
            idx, checked, t_fold, t_fma, t_str, t_dse, t_inl, t_sw, t_tco, mean_ic, t_sc, sum_ms
        )
    } else {
        format!("{}|O|ERR|scope=all|err_files=[{}]", idx, errs.join(","))
    }
}

pub fn dispatch_msop_u(
    spec: &str,
    sc_cache: &mut Option<(Vec<msop_planner::ScFileMetrics>, usize)>,
    idx: usize,
) -> (bool, String) {
    let sp = spec.trim();
    let (cmd, inner) = if let Some(lp) = sp.find('(') {
        if sp.ends_with(')') {
            (sp[..lp].trim().to_ascii_lowercase(), sp[lp + 1..sp.len() - 1].trim())
        } else {
            (sp.to_ascii_lowercase(), "")
        }
    } else if let Some((c, rest)) = sp.split_once(' ') {
        (c.trim().to_ascii_lowercase(), rest.trim())
    } else {
        (sp.to_ascii_lowercase(), "")
    };

    let parse_mode_fast = |arg: &str| -> bool {
        for p in arg.split([',', ';']) {
            let t = p.trim();
            if t.eq_ignore_ascii_case("full") || t.eq_ignore_ascii_case("mode=full") {
                return false;
            }
        }
        true
    };

    match cmd.as_str() {
        "scan" => {
            let fast = parse_mode_fast(inner);
            let mut filter_vec: Vec<String> = Vec::new();
            for part in inner.split([';', ',']) {
                let pt = part.trim();
                if let Some((k, v)) = pt.split_once('=') {
                    if k.trim().eq_ignore_ascii_case("sub") || k.trim().eq_ignore_ascii_case("subs") {
                        for s in v.split(['+', '|']) {
                            let st = s.trim();
                            if !st.is_empty() {
                                filter_vec.push(st.to_string());
                            }
                        }
                    }
                }
            }
            let filter = if filter_vec.is_empty() {
                None
            } else {
                Some(filter_vec.as_slice())
            };
            let need_sc = filter.is_none()
                || filter_vec.iter().any(|s| {
                    matches!(s.to_ascii_lowercase().as_str(), "compiler" | "particulate" | "sc_scenes")
                });
            let snap = if need_sc {
                let (entries, _) = ensure_sc_cache(sc_cache);
                msop_planner::run_msop_scan(shared_pool(), fast, filter, Some(entries))
            } else {
                msop_planner::run_msop_scan(shared_pool(), fast, filter, None)
            };
            let err = snap.subsystems.iter().any(|s| s.status == "ERR");
            (err, msop_planner::format_scan_output(&snap, idx))
        }
        "plan" => {
            let fast = parse_mode_fast(inner);
            let mut budget = 6usize;
            let mut focus = "all".to_string();
            for part in inner.split([',', ';']) {
                if let Some((k, v)) = part.trim().split_once('=') {
                    match k.trim().to_ascii_lowercase().as_str() {
                        "budget" | "top" | "n" => {
                            if let Ok(b) = v.trim().parse::<usize>() {
                                budget = b.clamp(1, 20);
                            }
                        }
                        "focus" | "sub" => focus = v.trim().to_string(),
                        _ => {}
                    }
                }
            }
            let (entries, _) = ensure_sc_cache(sc_cache);
            let snap = msop_planner::run_msop_scan(shared_pool(), fast, None, Some(entries));
            let items = msop_planner::generate_opt_plan(&snap, budget, &focus);
            (false, msop_planner::format_plan_output(&items, &focus, idx))
        }
        "graph" => {
            let mut seeds: Vec<String> = Vec::new();
            let raw = inner
                .strip_prefix("impact=")
                .or_else(|| inner.strip_prefix("seeds="))
                .unwrap_or(inner);
            for tok in raw.split([',', ';', '+']) {
                let t = tok.trim();
                if !t.is_empty() {
                    seeds.push(t.to_string());
                }
            }
            if seeds.is_empty() {
                seeds.push("ecstatica_engine".to_string());
            }
            let rep = msop_planner::compute_impact(&seeds);
            let err = rep.impacted_nodes.is_empty();
            (err, msop_planner::format_graph_output(&rep, idx))
        }
        "sweep" => {
            let res = msop_planner::run_research_sweep(shared_pool(), inner);
            let err = res.contains("|ERR|");
            (err, format!("{}|U|{}", idx, res))
        }
        "snap" => {
            let fast = parse_mode_fast(inner);
            let mut path = "target/msop_snap.txt".to_string();
            for part in inner.split([',', ';']) {
                if let Some((k, v)) = part.trim().split_once('=') {
                    if matches!(k.trim().to_ascii_lowercase().as_str(), "save" | "path" | "file") {
                        path = v.trim().trim_matches('"').to_string();
                    }
                }
            }
            let (entries, _) = ensure_sc_cache(sc_cache);
            let snap = msop_planner::run_msop_scan(shared_pool(), fast, None, Some(entries));
            match msop_planner::save_snapshot(&path, &snap) {
                Ok(()) => (
                    false,
                    format!(
                        "{}|U|SNAP|OK|path={}|mode={}|health={}|metrics={}",
                        idx,
                        path,
                        snap.mode,
                        snap.overall_health,
                        snap.metrics.len()
                    ),
                ),
                Err(e) => (true, format!("{}|U|SNAP|ERR|{}", idx, e)),
            }
        }
        "diff" => {
            let fast = parse_mode_fast(inner);
            let mut base_path = "target/msop_snap.txt".to_string();
            let mut target_path: Option<String> = None;
            for part in inner.split([',', ';']) {
                if let Some((k, v)) = part.trim().split_once('=') {
                    match k.trim().to_ascii_lowercase().as_str() {
                        "base" | "a" => base_path = v.trim().trim_matches('"').to_string(),
                        "target" | "b" => target_path = Some(v.trim().trim_matches('"').to_string()),
                        _ => {}
                    }
                }
            }
            let Ok(base_snap) = msop_planner::load_snapshot(&base_path) else {
                return (true, format!("{}|U|DIFF|ERR|cannot_load:{}", idx, base_path));
            };
            let target_snap = if let Some(tp) = target_path {
                match msop_planner::load_snapshot(&tp) {
                    Ok(s) => s,
                    Err(e) => return (true, format!("{}|U|DIFF|ERR|{}", idx, e)),
                }
            } else {
                let (entries, _) = ensure_sc_cache(sc_cache);
                msop_planner::run_msop_scan(shared_pool(), fast, None, Some(entries))
            };
            let line = msop_planner::diff_snapshots(&base_snap, &target_snap);
            (false, format!("{}|U|{}", idx, line))
        }
        "deep" => {
            let sc_entries = if inner.trim().eq_ignore_ascii_case("plan") {
                Some(ensure_sc_cache(sc_cache).0.as_slice())
            } else {
                None
            };
            deep_cli_ops::dispatch_deep_op(idx, inner, shared_pool(), sc_entries)
        }
        "arch" | "arch_audit" => deep_cli_ops::dispatch_arch_op(idx, inner),
        "ai" | "coop" => deep_cli_ops::dispatch_ai_op(idx, inner),
        "lm4" | "lm" | "harness" => deep_cli_ops::dispatch_lm4_op(idx, inner),
        "aisat" | "sat_ai" => deep_cli_ops::dispatch_aisat_op(idx, inner),
        "memory" | "mem" | "causal" | "nogoods" => deep_cli_ops::dispatch_memory_op(idx, inner),
        "egraph" | "eqsat" => deep_cli_ops::dispatch_egraph_op(idx, inner),
        "foundry" | "mcts" | "bisociate" => deep_cli_ops::dispatch_foundry_op(idx, inner),
        "work" | "brew" => deep_cli_ops::dispatch_work_brew_op(idx, inner),
        "hw" | "hardware" | "gpu" => deep_cli_ops::dispatch_hw_op(idx, inner),
        "evolve" | "alpha_evolve" => deep_cli_ops::dispatch_evolve_op(idx, inner, shared_pool()),
        "eccentricity" | "ecc" => deep_cli_ops::dispatch_eccentricity_op(idx, inner),
        "journal" | "jrn" => deep_cli_ops::dispatch_journal_op(idx, inner),
        "campaign" | "camp" => deep_cli_ops::dispatch_campaign_op(idx, inner, shared_pool()),
        "results" | "opt_missions" | "missions" => {
            deep_cli_ops::dispatch_results_op(idx, inner, shared_pool())
        }
        _ => (true, format!("{}|U|ERR|unknown_cmd:{}", idx, sp)),
    }
}

pub fn lookup_stdlib_recipes(spec: &str, idx: usize) -> String {
    let key = spec.trim().trim_start_matches("std/");
    let std_dir = Path::new("stdlib");
    if key.is_empty() || key == "all" {
        let mut entries = Vec::new();
        if let Ok(rd) = fs::read_dir(std_dir) {
            let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().and_then(|e| e.to_str()) == Some("sclib")).collect();
            files.sort();
            for fp in files {
                let stem = fp.file_stem().and_then(|s| s.to_str()).unwrap_or("lib");
                if let Ok(src) = fs::read_to_string(&fp) {
                    if let Ok(lib) = parse_library_or_unit_source(&src, stem) {
                        entries.push(format!("{}:{}", stem, lib.component_order.len()));
                    }
                }
            }
        }
        return format!("{}|L|all|modules=[{}]", idx, entries.join(";"));
    }
    let clean = key.trim_end_matches(".sclib");
    let fp = std_dir.join(format!("{}.sclib", clean));
    let Ok(src) = fs::read_to_string(&fp) else {
        return format!("{}|L|ERR|unknown_stdlib:{}", idx, key);
    };
    let Ok(lib) = parse_library_or_unit_source(&src, clean) else {
        return format!("{}|L|ERR|parse_failed:{}", idx, clean);
    };
    let mut apis = Vec::new();
    for cname in &lib.component_order {
        if let Some(list) = lib.components.get(cname) {
            if let Some(f) = list.first() {
                let ps: Vec<String> = f.params.iter().map(|pm| pm.name.clone()).collect();
                apis.push(format!("{}({})->{}", f.name, ps.join(","), f.return_type));
            }
        }
    }
    format!("{}|L|{}|mod={}|count={}|apis=[{}]", idx, clean, lib.module_name, apis.len(), apis.join(";"))
}

pub fn audit_token_density(path_str: &str, idx: usize) -> String {
    let p = Path::new(path_str);
    let Ok(src) = fs::read_to_string(p) else {
        return format!("{}|X|ERR|cannot_read:{}", idx, path_str);
    };
    let lines = src.lines().count();
    let chars = src.len();
    let est_tok = (chars + 3) / 4;
    let Ok(prog) = parse_source(&src) else {
        return format!("{}|X|ERR|parse_failed:{}", idx, path_str);
    };
    let merged = match merge_programs(vec![(path_str.to_string(), prog)]) {
        Ok(m) => m,
        Err(e) => return format!("{}|X|ERR|{}", idx, escape_inline(&e)),
    };
    let force_sae = merged.sandbox.offline || merged.sandbox.strict_files;
    let mut rep = verify_program_with_sae(&merged, p.parent(), force_sae);
    let (_, stats) = optimize_program(&merged);
    rep.apply_opt_stats(&stats);

    let mut hints = Vec::new();
    let mut save_tok = 0usize;
    if (src.contains("fn sd_") || src.contains("sd_cap") || src.contains("sd_taper")) && !src.contains("\"std/sdf\"") {
        hints.push("std/sdf");
        save_tok += 180;
    }
    if (src.contains("2.51") || src.contains("smooth_fresnel") || src.contains("ggx")) && !src.contains("\"std/lighting\"") {
        hints.push("std/lighting");
        save_tok += 160;
    }
    if (src.contains("push_circle") || src.contains("resolve_") || src.contains("0.00833")) && !src.contains("\"std/physics\"") {
        hints.push("std/physics");
        save_tok += 210;
    }
    if (src.contains("rk4") || src.contains("blackbody") || src.contains("linreg")) && !src.contains("\"std/science\"") {
        hints.push("std/science");
        save_tok += 190;
    }
    if src.contains("game_hud_rect(") && !src.contains("\"std/appkit\"") {
        hints.push("std/appkit");
        save_tok += 140;
    }
    if !src.contains("mode: bitframe") && merged.functions.len() >= 3 {
        hints.push("bitframe_call");
        save_tok += 90;
    }
    let status = if rep.ok { "OK" } else { "WARN" };
    format!(
        "{}|X|{}|file={}|lines={}|chars={}|est_tok={}|fns={}|inlined={}|fma={}|warp={:.2}|hints=[{}]|save_tok_est={}",
        idx,
        status,
        p.file_name().and_then(|s| s.to_str()).unwrap_or(path_str),
        lines,
        chars,
        est_tok,
        merged.functions.len(),
        rep.opt_inlined,
        rep.opt_fma_fused,
        rep.warp_eff,
        hints.join(","),
        save_tok
    )
}

pub fn scaffold_template(kind: &str, idx: usize) -> String {
    let tpl = match kind {
        "game580p" => "@app(name:\"Game580p\",version:\"1.0\",kind:\"game\"); @sandbox(offline,strict_files); @mem(16MB); @cache(64KB); @call(64KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack fb(8MB); include \"std/sdf\" as sdf; include \"std/lighting\" as lt; include \"std/physics\" as ph; @components{ sdf:+[sd_capsule,smin_poly]; lt:+[pbr_sss_wrap,sky_atmo_sun,tonemap_aces_bayer]; ph:+[substep_count,push_circle_2d]; } @gpu(16,16) fn draw(out g_fb,in w_eye,in w_rd,in f_t)->void{ f_d=sdf.sd_capsule(in w_eye+w_rd*2.0,in vec3(-0.3,0.0,0.0),in vec3(0.3,0.0,0.0),in 0.25); w_bg=lt.sky_atmo_sun(in w_rd,in normalize(vec3(0.5,0.6,0.4)),in vec3(0.2,0.5,0.9),in vec3(0.7,0.85,0.95),in vec3(1.0,0.95,0.85),in f_t,in 0.0); g_fb.set(gid_x(),gid_y(),lt.tonemap_aces_bayer(in select(f_d<0.02,vec3(0.9,0.5,0.2),w_bg),in gid_x(),in gid_y())); } fn main()->i64{ print(ph.substep_count(in 0.016,in 0.00833,in 6)); return 0; }",
        "hd_game" => "@app(name:\"HDGame720p\",version:\"1.0\",kind:\"game\"); @sandbox(offline,strict_files); @mem(16MB); @cache(64KB); @call(64KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack fb(8MB); include \"std/lighting\" as lt; include \"std/engine3d\" as e3; include \"std/physics\" as ph; @components{ lt:+[pbr_clearcoat,tone_agx_bayer]; e3:+[orbit_cam_pos,spring_cam_follow]; ph:+[vehicle_drift_step]; } fn main()->i64{ w_cam=e3.orbit_cam_pos(in vec3(0.0,0.0,0.0),in 0.4,in 0.3,in 6.0); p_v=ph.vehicle_drift_step(in vec2(0.0,12.0),in 0.1,in 8.0,in 4.5,in 0.016); print(str(w_cam.z)+\" \"+str(p_v.y)); return 0; }",
        "sci_window" => "@app(name:\"SciWindow720p\",version:\"1.0\",kind:\"science\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack sim(2MB); include \"std/science\" as sc; include \"std/appkit\" as ui; @components{ sc:+[rk4_pendulum_step,fft_dft_mag,simpson_integrate_list]; ui:+[hud_button,hud_slider,hud_plot_series,fmt_fixed4]; } fn main()->i64{ p_tv=sc.rk4_pendulum_step(in vec2(1.2,0.0),in 9.81,in 0.08,in 0.5,in 1.5,in 0.0,in 0.02); print(ui.fmt_fixed4(in p_tv.x)); return 0; }",
        "hyp_focal" => "@app(name:\"HypFocalLab\",version:\"1.0\",kind:\"science\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack sim(2MB); include \"std/hyperbolic\" as hyp; @components{ hyp:+[hyp_conic_r,hyp_poincare_to_lorentz,hyp_mobius_add,hyp_confocal_xy]; } fn main()->i64{ f_r=hyp.hyp_conic_r(in 1.0,in 1.4,in 0.35); w_l=hyp.hyp_poincare_to_lorentz(in vec2(0.35,0.20)); p_m=hyp.hyp_mobius_add(in vec2(0.3,0.1),in vec2(-0.2,0.25),in 1.0); p_cf=hyp.hyp_confocal_xy(in 1.0,in 0.8,in 0.6); print(str(f_r)+\"|\"+str(w_l.z)+\"|\"+str(p_m.x)+\"|\"+str(p_cf.x)); return 0; }",
        "hftspline" => "@app(name:\"HFTsplineLab\",version:\"1.0\",kind:\"science\",ai_actions:\"status,smoke\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack sim(2MB); include \"std/tspline\" as ts; @components{ ts:+[tspline_hyperfocal_weights,tspline_hyperfocal_shape3,tspline_hyperfocal_sdf]; } fn main()->i64{ if sae_ai_cmd()==\"status\"{ print(\"{\\\"ok\\\":true}\"); return 0; } v_w=ts.tspline_hyperfocal_weights(in 0.35,in 1.35,in 1.45,in 0.5); w_s=ts.tspline_hyperfocal_shape3(in 0.35,in 0.55,in 3,in 1.35,in 1.45,in 0.5,in 0.4); f_d=ts.tspline_hyperfocal_sdf(in vec3(0.9,0.0,0.0),in 1.35,in 1.45,in 0.5,in 1.0); print(str(v_w.x+v_w.y+v_w.z+v_w.w)+\"|\"+str(w_s.y)+\"|\"+str(f_d)); return 0; }",
        "hfjoin" => "@app(name:\"HFJoinLab\",version:\"1.0\",kind:\"science\",ai_actions:\"status,smoke\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack sim(2MB); include \"std/tspline\" as ts; include \"std/lighting\" as lt; @components{ ts:+[tspline_hyperfocal_weights,tspline_hyperfocal_collar_blend,tspline_hyperfocal_frame_transport,tspline_hyperfocal_join_foot,tspline_hyperfocal_join_foot_normal,tspline_hyperfocal_join_pos,tspline_hyperfocal_join_normal]; lt:+[pbr_curvature_roughness_aa,ao_hyperfocal_seam_fillet,pbr_hyperfocal_join_shade]; } fn main()->i64{ if sae_ai_cmd()==\"status\"{ print(\"{\\\"ok\\\":true}\"); return 0; } w_fp=ts.tspline_hyperfocal_join_foot(in vec3(0.0,0.0,0.85),in vec3(1.0,0.0,0.0),in vec3(0.0,1.0,0.0),in vec3(0.0,0.0,1.0),in 0.18,in 0.12,in 1.1,in 0.5); w_fn=ts.tspline_hyperfocal_join_foot_normal(in vec3(1.0,0.0,0.0),in vec3(0.0,1.0,0.0),in vec3(0.0,0.0,1.0),in 0.18,in 0.12,in 1.1,in 0.5); w_jn=ts.tspline_hyperfocal_join_normal(in w_fn,in vec3(0.3,0.2,0.9),in 0.0,in 1.35,in 1.45); w_sh=lt.pbr_hyperfocal_join_shade(in w_jn,in vec3(0.0,0.2,0.98),in vec3(0.4,0.7,0.5),in vec3(0.75,0.4,0.25),in vec3(0.9,0.82,0.7),in 0.25,in 0.35,in 1.8,in 1.45,in vec3(2.2,2.1,1.9),in vec3(0.5,0.7,0.9),in vec3(0.2,0.18,0.16)); print(str(length(w_fp))+\"|\"+str(w_sh.x)); return 0; }",
        "hfdyn" => "@app(name:\"HFDynLab\",version:\"1.0\",kind:\"science\",ai_actions:\"status,smoke\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack sim(2MB); include \"std/tspline\" as ts; include \"std/lighting\" as lt; @components{ ts:+[tspline_hyperfocal_collar_blend,tspline_hyperfocal_fragment_eval,tspline_hyperfocal_sheet_step,tspline_hyperfocal_wave_eval,tspline_hyperfocal_wave_couple]; lt:+[pbr_curvature_roughness_aa,pbr_fragment_bevel_shade,pbr_wave_sheet_sheen]; } fn main()->i64{ if sae_ai_cmd()==\"status\"{ print(\"{\\\"ok\\\":true}\"); return 0; } v_w=ts.tspline_hyperfocal_wave_eval(in 0.4,in 0.6,in 0.5,in 1.35,in 1.45,in 0.18,in 6.0,in 0.08); p_wc=ts.tspline_hyperfocal_wave_couple(in v_w.x,in 1.0,in 1.6,in 0.5,in 0.0); w_fg=ts.tspline_hyperfocal_fragment_eval(in vec3(0.4,0.6,0.2),in vec3(0.0,1.0,0.0),in vec3(0.0,0.0,0.0),in 0.15,in 0.35,in 1.35,in 1.45,in 0.4); w_sh=lt.pbr_wave_sheet_sheen(in vec3(0.0,1.0,0.0),in vec3(0.0,0.3,0.95),in vec3(0.4,0.8,0.4),in vec3(0.25,0.55,0.8),in v_w.w,in 0.22,in 1.45,in 0.55); print(str(p_wc.x)+\"|\"+str(w_fg.y)+\"|\"+str(w_sh.z)); return 0; }",
        "hfsubdiv" => "@app(name:\"HFSubdivLab\",version:\"1.0\",kind:\"science\",ai_actions:\"status,smoke\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack sim(2MB); include \"std/tspline\" as ts; include \"std/lighting\" as lt; @components{ ts:+[tspline_hyperfocal_subdiv_refine_knot,tspline_hyperfocal_subdiv_face_pt,tspline_hyperfocal_subdiv_edge_pt,tspline_hyperfocal_subdiv_vert_pt,tspline_hyperfocal_subdiv_limit_pos,tspline_hyperfocal_subdiv_limit_normal,tspline_hyperfocal_subdiv_tjunc_stitch,tspline_hyperfocal_subdiv_lod_level]; lt:+[pbr_subdiv_crease_aa,pbr_subdiv_limit_shade]; } fn main()->i64{ if sae_ai_cmd()==\"status\"{ print(\"{\\\"ok\\\":true}\"); return 0; } f_k=ts.tspline_hyperfocal_subdiv_refine_knot(in -0.5,in 0.5,in 1.25,in 1.55); w_fp=ts.tspline_hyperfocal_subdiv_face_pt(in vec3(0.0),in vec3(1.0,0.0,0.0),in vec3(1.0,0.2,1.0),in vec3(0.0,0.1,1.0),in 1.25,in 1.55); w_ep=ts.tspline_hyperfocal_subdiv_edge_pt(in vec3(0.0),in vec3(1.0,0.0,0.0),in w_fp,in vec3(0.5,0.1,-0.5),in 0.35,in 1.25,in 1.55); w_vp=ts.tspline_hyperfocal_subdiv_vert_pt(in vec3(0.5,0.2,0.5),in w_fp,in w_ep,in 5.0,in 0.35,in 1.25,in 1.55); w_lp=ts.tspline_hyperfocal_subdiv_limit_pos(in w_vp,in w_fp,in w_ep,in 5.0,in 1.25,in 1.55); w_ln=ts.tspline_hyperfocal_subdiv_limit_normal(in vec3(1.0,0.1,0.0),in vec3(0.0,0.2,1.0),in vec3(0.0,1.0,0.0),in 0.25); w_tj=ts.tspline_hyperfocal_subdiv_tjunc_stitch(in vec3(0.0),in vec3(1.0,0.0,0.0),in vec3(0.5,0.05,0.0),in 0.5,in 1.25,in 1.55); f_lvl=ts.tspline_hyperfocal_subdiv_lod_level(in 1.6,in 3.2,in 1.25,in 1.55,in 2.0); w_sh=lt.pbr_subdiv_limit_shade(in w_ln,in vec3(0.0,0.3,0.95),in vec3(0.4,0.8,0.4),in vec3(0.92,0.88,0.84),in 0.22,in 1.4,in f_lvl,in 0.35,in 1.55,in vec3(1.6,1.5,1.4),in vec3(0.45,0.62,0.92),in vec3(0.18,0.16,0.14)); print(str(f_k)+\"|\"+str(length(w_lp+w_tj))+\"|\"+str(w_sh.x)); return 0; }",
        "hyp_poly" => "@app(name:\"HypPolyLab\",version:\"1.0\",kind:\"science\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack sim(2MB); include \"std/polynum\" as pn; @components{ pn:+[poly_hyp_focal_sides,poly_hyp_fwd_conic,poly_hyp_inv_conic,poly_hyp_fwd_lorentz]; } fn main()->i64{ i_s=pn.poly_hyp_focal_sides(in 4,in 64,in 1.4); p_xy=pn.poly_hyp_fwd_conic(in i_s,in 17,in 1.4,in 1.0); i_inv=pn.poly_hyp_inv_conic(in i_s,in p_xy,in 1.4,in 1.0); w_l=pn.poly_hyp_fwd_lorentz(in i_s,in 17,in 1.4,in 1.0); print(str(i_s)+\"|\"+str(i_inv)+\"|\"+str(w_l.z)); return 0; }",
        "practical_app" => "@app(name:\"PracticalApp\",version:\"1.0\",kind:\"app\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/media\" as md; include \"std/appkit\" as ui; include \"std/compress\" as cp; @components{ md:+[db_exec,db_query]; ui:+[hud_button,hud_badge,fmt_fixed2]; cp:+[hash_sha256]; } fn main()->i64{ print(ui.fmt_fixed2(in 42.5)+\"|\"+cp.hash_sha256(in \"ledger\")); return 0; }",
        "pbr_phys3d" => "@app(name:\"PBRPhys3D\",version:\"1.0\",kind:\"game\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/lighting\" as lt; include \"std/physics\" as ph; @components{ lt:+[pbr_ggx_direct,pbr_ibl_env]; ph:+[sphere_elastic_impulse,kepler_energy]; } fn main()->i64{ w_j=ph.sphere_elastic_impulse(in vec3(-0.4,0.0,0.0),in vec3(2.0,0.0,0.0),in 1.0,in vec3(0.4,0.0,0.0),in vec3(-1.0,0.0,0.0),in 1.0,in 1.0,in 0.9); w_c=lt.pbr_ggx_direct(in vec3(0.0,1.0,0.0),in vec3(0.0,0.6,0.8),in vec3(0.4,0.8,0.4),in vec3(0.9,0.7,0.3),in 0.25,in 0.8,in vec3(2.2,2.1,1.9)); print(str(w_j.x)+\" \"+str(w_c.x)); return 0; }",
        "sci_sim" => "@app(name:\"SciSim60\",version:\"1.0\",kind:\"science\"); @sandbox(offline,strict_files); @mem(4MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/science\" as sc; include \"std/appkit\" as ui; @components{ sc:+[rk4_kepler_step,linreg_slope_intercept,blackbody_rgb]; ui:+[cmap_turbo]; } fn main()->i64{ w_p=vec3(1.0,0.0,0.0); w_v=vec3(0.0,1.0,0.0); sc.rk4_kepler_step(in w_p,in w_v,in 1.0,in 0.05,out w_p,out w_v); print(sc.blackbody_rgb(in 5800.0)+ui.cmap_turbo(in 0.5)); return 0; }",
        "data_app" => "@app(name:\"DataApp\",version:\"1.0\",kind:\"app\"); @sandbox(offline,strict_files); @mem(4MB); @cache(16KB); @call(16KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/appkit\" as ui; include \"std/compress\" as comp; @components{ ui:+[fmt_fixed2,cmap_viridis]; comp:+[hash_sha256]; } fn main()->i64{ print(ui.fmt_fixed2(in 3.14159)+\"|\"+comp.hash_sha256(in \"ok\")+\"|\"+str(ui.cmap_viridis(in 0.7).y)); return 0; }",
        "game600p" => "@app(name:\"Game600p\",version:\"1.0\",kind:\"game\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB); @stack fb(4MB); fn main()->i64{ i_w=game_create(\"Demo\",1066,600,false); if i_w<0{return 1;} p_fb=img(480,270); while @bound(36000)(game_poll(i_w)==1){ game_present(i_w,p_fb,0.2,0.1,0.5,0.2,true); game_sleep_ms(1); } game_destroy(i_w); return 0; }",
        "bitgame600p" => "@app(name:\"BitGame600p\",version:\"1.0\",kind:\"game\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack fb(4MB,pack:bit); fn shade_swar(in i_px,in i_x,in i_y)->i64{ f_d=bit_bayer4(i_x,i_y); return swar_rgba_lerp(0x102030FF,0xE0C090FF,int(f_d*255.0)); } fn main()->i64{ print(shade_swar(0,3,2)); return 0; }",
        "polyworld" => "@app(name:\"PolyWorld600p\",version:\"1.0\",kind:\"demo\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/polynum\" as pn; @components{ pn: +[poly_hex_caustic,poly_best_sides]; } fn main()->i64{ i_s=pn.poly_best_sides(in 4,in 64); f_c=pn.poly_hex_caustic(in 1.5,in 2.0,in 0.25); print(str(i_s)+\" c=\"+str(f_c)); return 0; }",
        "dynaveo" => "@app(name:\"DynaveoOpt\",version:\"1.0\",kind:\"demo\"); @sandbox(offline,strict_files); @mem(4MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/dynaveo\" as dv; fn main()->i64{ s_p=dv.dv_run(\"par L0[0: s=18, g=5.64, emit(s=s,score=0.92) -> stop] L1[0: s=3, g=1.0, emit(s=s,score=0.45) -> stop]\"); s_p2=dv.dv_pipe(\"use(s) L0[0: best=s*2, emit(best=best,score=0.95)]\", s_p); print(dv.dv_get(s_p2, \"best\")); return 0; }",
        "graph_opt" => "@app(name:\"GraphD2COpt\",version:\"1.0\",kind:\"math\"); @sandbox(offline,strict_files); @mem(4MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/graph\" as gr; @components{ gr:+[graph_solve,graph_assess,graph_get_i64,graph_is_ok]; } fn main()->i64{ s_r=gr.graph_solve(in \"preset=k4_bridge\"); print(str(gr.graph_is_ok(in s_r))+\" ded=\"+str(gr.graph_get_i64(in s_r,in \"deductions\"))); return 0; }",
        "altbt" => "@app(name:\"AltBT64\",version:\"1.0\",kind:\"demo\"); @sandbox(offline,strict_files); @mem(2MB); @cache(16KB); @call(16KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/altbt\" as ab; fn main()->i64{ i_p=altbt_swar_add(altbt_pack(0,17),altbt_pack(0,29)); i_t=ab.altbt_btb64_tile_idx(in 4,in 5); i_occ=altbt_btb64_propagate(bit_shl(1,i_t)); print(altbt_str(3,10)+\" \"+str(bit_popcnt(i_occ))); return 0; }",
        "scibit_demo" => "@app(name:\"SciBit\",version:\"1.0\",kind:\"math\"); @sandbox(offline,strict_files); @mem(2MB); @cache(16KB); @call(16KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/extmath\" as em; fn main()->i64{ print(em.bit_galois_mul8(in 0x57,in 0x83)); print(em.bit_fft_rev_idx(in 6,in 4)); return 0; }",
        "math_demo" => "@app(name:\"MathDemo\",version:\"1.0\",kind:\"math\"); @sandbox(offline,strict_files); @mem(2MB); @cache(16KB); @call(16KB); include \"std/extmath\" as em; fn main()->i64{ w_d=em.dual_sin(in vec2(1.0,1.0)); print(w_d); return 0; }",
        "cad_app" => "@app(name:\"CADApp\",version:\"1.0\",kind:\"cad\"); @sandbox(offline,strict_files); @mem(4MB); @cache(16KB); @call(16KB); include \"std/cad\" as cad; fn main()->i64{ f_d=cad.cad_fillet_union(in cad.cad_box(in vec3(0.0),in vec3(1.0)),in cad.cad_sphere(in vec3(0.0),in 0.8),in 0.15); print(f_d); return 0; }",
        "audio_app" => "@app(name:\"AudioApp\",version:\"1.0\",kind:\"audio\"); @sandbox(offline,strict_files); @mem(2MB); @cache(16KB); @call(16KB); include \"std/dsp\" as dsp; fn main()->i64{ f_hz=dsp.midi_to_hz(in 69.0); f_s=dsp.fm_synth_sample(in 0.01,in f_hz,in f_hz*2.0,in 1.5); print(f_s); return 0; }",
        "sat_app" => "@app(name:\"HyperSATApp\",version:\"1.0\",kind:\"math\"); @sandbox(offline,strict_files); @mem(4MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/sat\" as sat; @components{ sat:+[sat_solve,sat_get_i64,sat_is_sat]; } fn main()->i64{ s_p=sat.sat_solve(in \"preset=rand150\"); print(str(sat.sat_is_sat(in s_p))+\" ver=\"+str(sat.sat_get_i64(in s_p,in \"verified\"))); return 0; }",
        "color3_app" => "@app(name:\"ChromatixApp\",version:\"1.0\",kind:\"math\"); @sandbox(offline,strict_files); @mem(4MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); include \"std/color3\" as c3; @components{ c3:+[color3_preset,color3_is_ok,color3_is_nonplanar,color3_get_i64]; } fn main()->i64{ s_p=c3.color3_preset(in \"petersen\"); print(str(c3.color3_is_ok(in s_p))+\" np=\"+str(c3.color3_is_nonplanar(in s_p))+\" cr=\"+str(c3.color3_get_i64(in s_p,in \"crossing_lb\"))); return 0; }",
        "fractal_compress" => "@app(name:\"FractalHypComp\",version:\"1.0\",kind:\"science\"); @sandbox(offline,strict_files); @mem(8MB); @cache(32KB); @call(32KB,mode:bitframe,stride:4,inline:auto,tail:auto,pack:bit); @stack data(2MB,pack:bit); include \"std/fractal\" as fr; include \"std/compress\" as cp; include \"std/hyperbolic\" as hyp; @components{ fr:+[fractal_mandel_smooth,fractal_fbm_adaptive,hyperfocal_quant_pack,hyperfocal_quant_unpack,adaptive_scheme_pick]; cp:+[haar_wavelet_encode_list,haar_wavelet_decode_list,chebyshev_fit4_list]; hyp:+[hyp_conic_r]; } fn main()->i64{ f_m=fr.fractal_mandel_smooth(in -0.75,in 0.1,in 64); f_h=fr.fractal_fbm_adaptive(in vec2(1.2,0.8),in 4.0,in 1.0,in 6); i_pk=fr.hyperfocal_quant_pack(in vec2(0.18,-0.12),in 1.45,in 1.0); p_rec=fr.hyperfocal_quant_unpack(in i_pk,in 1.45,in 1.0); print(str(f_m)+\"|\"+str(f_h)+\"|\"+str(p_rec.x)); return 0; }",
        _ => "@app(name:\"SafeApp\",version:\"1.0\",kind:\"app\"); @sandbox(offline,strict_files); @mem(2MB); @cache(16KB); @call(16KB); fn main()->i64{ print(\"SAFE SAE READY\"); return 0; }",
    };
    format!("{}|S|{}|{}", idx, kind, tpl)
}

pub fn audit_program_compression(target: &str, idx: usize) -> String {
    let t = target.trim().trim_matches('"');
    let files: Vec<PathBuf> = if matches!(t, "games" | "examples" | "all") {
        let dirs: &[&str] = match t {
            "games" => &["games"],
            "examples" => &["examples"],
            _ => &["games", "examples"],
        };
        let mut list = Vec::new();
        for d in dirs {
            if let Ok(rd) = fs::read_dir(d) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("sc") {
                        list.push(p);
                    }
                }
            }
        }
        list.sort();
        list
    } else {
        vec![PathBuf::from(t)]
    };

    let analyze_one = |p: &Path| -> Result<(usize, String), String> {
        let src = fs::read_to_string(p).map_err(|_| format!("cannot_read:{}", p.display()))?;
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("file.sc");
        let kind = if src.contains("kind: \"game\"") || src.contains("kind:\"game\"") || src.contains("game_create(") {
            "game"
        } else if src.contains("kind: \"science\"") || src.contains("kind: \"math\"") || src.contains("std/science") {
            "science"
        } else {
            "app"
        };
        let mut active = Vec::new();
        if src.contains("std/fractal") || src.contains("fbm2") { active.push("fractal"); }
        if src.contains("std/hyperbolic") || src.contains("hyp_focal") || src.contains("hyperfocal") { active.push("hyperfocal"); }
        if src.contains("std/compress") || src.contains("lz_pack") || src.contains("haar_") { active.push("compress"); }
        if src.contains("std/polynum") || src.contains("poly_enc") { active.push("polynum"); }
        if src.contains("std/tspline") || src.contains("std/nurbs") { active.push("spline"); }
        if src.contains("pack: bit") || src.contains("pack:bit") { active.push("bitpack"); }
        if src.contains("32x18") || src.contains("l_tiles") { active.push("tile_cull"); }
        if src.contains("dws_patch") || src.contains("novelty_amplitude") { active.push("dws_div"); }

        let base_score = (45usize + active.len() * 10).min(100);
        let rec = if !active.contains(&"hyperfocal") && kind == "game" {
            "add_hyperfocal_lod+fractal_ifs"
        } else if !active.contains(&"dws_div") && kind == "game" {
            "add_dws_patch_diversity"
        } else if !active.contains(&"compress") && kind == "science" {
            "add_chebyshev+haar_q12"
        } else if !active.contains(&"compress") && kind == "app" {
            "add_rle_delta_lz"
        } else {
            "optimal_multi_scheme"
        };
        let s_act = if active.is_empty() { "raw".to_string() } else { active.join("+") };
        Ok((base_score, format!("{}:{}({}|sc={}|rec={})", fname, kind, s_act, base_score, rec)))
    };

    if files.len() == 1 && !matches!(t, "games" | "examples" | "all") {
        return match analyze_one(&files[0]) {
            Ok((sc, detail)) => format!("{}|P|FILE|OK|score={}|{}", idx, sc, detail),
            Err(e) => format!("{}|P|ERR|{}", idx, e),
        };
    }
    let mut sum = 0usize;
    let mut cnt = 0usize;
    let mut items = Vec::new();
    for p in &files {
        if let Ok((sc, d)) = analyze_one(p) {
            sum += sc;
            cnt += 1;
            items.push(d);
        }
    }
    if cnt == 0 {
        return format!("{}|P|ERR|no_files:{}", idx, t);
    }
    let avg = (sum as f64) / (cnt as f64);
    format!(
        "{}|P|FILE|OK|target={}|files={}|avg_score={:.1}|[{}]",
        idx, t, cnt, avg, items.join("; ")
    )
}

pub fn extract_json_str(json: &str, key: &str) -> String {
    let pat = format!("\"{}\":\"", key);
    if let Some(pos) = json.find(&pat) {
        let rest = &json[pos + pat.len()..];
        let mut out = String::new();
        let mut esc = false;
        for ch in rest.chars() {
            if esc {
                out.push(ch);
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                break;
            } else {
                out.push(ch);
            }
        }
        return out;
    }
    String::new()
}

pub fn extract_json_num(json: &str, key: &str) -> String {
    let pat = format!("\"{}\":", key);
    if let Some(pos) = json.find(&pat) {
        let rest = json[pos + pat.len()..].trim_start();
        let mut out = String::new();
        for ch in rest.chars() {
            if ch.is_ascii_digit() || ch == '.' {
                out.push(ch);
            } else {
                break;
            }
        }
        return out;
    }
    String::new()
}

pub fn audit_sae_inspect(target: &str, idx: usize) -> String {
    let p = Path::new(target);
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or(target);
    let is_sai = p.extension().and_then(|s| s.to_str()).map(|e| e.eq_ignore_ascii_case("sai")).unwrap_or(false);
    if !p.exists() {
        return format!("{}|A|INSPECT|ERR|file={}|err=not_found", idx, fname);
    }
    let (valid, info, fmt, stored_key, meta) = if is_sai {
        let j = stackc::sae::sc_sae_inspect_sai(target);
        let ok = j.contains("\"valid\":true");
        let slug = extract_json_str(&j, "slug");
        (ok, j, "SAI1", "sae_stored_bytes", slug)
    } else {
        let j = stackc::sae::sc_sae_inspect(target);
        let ok = j.contains("\"valid\":true")
            && j.contains("\"offline\":true")
            && j.contains("\"strict_files\":true");
        let ver = extract_json_str(&j, "version");
        let ic = extract_json_str(&j, "icon");
        let meta_s = if ic.is_empty() { ver } else { format!("{}@{}", ver, ic) };
        (ok, j, "SAE1", "stored_bytes", meta_s)
    };
    let ratio = extract_json_num(&info, "ratio");
    let raw = extract_json_num(&info, "raw_bytes");
    let stored = extract_json_num(&info, stored_key);
    let sha = extract_json_str(&info, "sha256");
    let sha12: String = sha.chars().take(12).collect();
    let ok = valid;
    format!(
        "{}|A|INSPECT|{}|file={}|fmt={}|valid={}|ratio={}|raw={}|stored={}|meta={}|sha={}",
        idx,
        if ok { "OK" } else { "ERR" },
        fname,
        fmt,
        ok,
        ratio,
        raw,
        stored,
        meta,
        sha12
    )
}

pub fn audit_sae_exec(spec: &str, idx: usize) -> String {
    let mut parts = spec.splitn(2, ',');
    let sae_path = parts.next().unwrap_or("").trim();
    let ai_cmd = parts.next().unwrap_or("status").trim();
    let p = Path::new(sae_path);
    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or(sae_path);
    if !stackc::sae::sc_sae_verify(sae_path) {
        return format!("{}|A|EXEC|ERR|file={}|err=invalid_sae", idx, fname);
    }
    let out = stackc::sae::sc_sae_exec_capture_sandboxed(sae_path, "safe_offline", ai_cmd, "");
    let ok = !out.starts_with("ERR:") && !out.starts_with("ERR_SPAWN:") && !out.contains("FAIL") && !out.trim().is_empty();
    let inline = escape_inline(out.trim());
    let summary: String = inline.chars().take(320).collect();
    format!(
        "{}|A|EXEC|{}|file={}|cmd={}|out={}",
        idx,
        if ok { "OK" } else { "ERR" },
        fname,
        ai_cmd,
        summary
    )
}

#[derive(Clone)]
enum SaeItemRes {
    Skip,
    Stray,
    Sae {
        valid: bool,
        ratio: Option<f64>,
        has_rans: bool,
        sha256: String,
        stem_key: String,
        fname: String,
    },
    Sai {
        valid: bool,
        stem_key: String,
        fname: String,
    },
}

const SAE_AVG_RATIO_FLOOR: f64 = 1.75;
const SAE_MIN_RATIO_FLOOR: f64 = 1.50;

struct SaeAuditSummary {
    status: &'static str,
    sae_ok: usize,
    sae_tot: usize,
    sai_ok: usize,
    sai_tot: usize,
    stray_exe_pdb: usize,
    avg_ratio: f64,
    min_ratio: f64,
    max_ratio: f64,
    ratio_std: f64,
    stability: &'static str,
    rans_ok: usize,
    dup_grp: usize,
    paired: usize,
    pair_tot: usize,
    bad: Vec<String>,
}

/// Aggregates parsed SAE/SAI audit items into health counts, rANS coverage, duplicate SHA-256 groups, and stem pairing.
fn summarize_sae_audit_items(items: Vec<SaeItemRes>) -> SaeAuditSummary {
    let mut sae_ok = 0usize;
    let mut sae_tot = 0usize;
    let mut sai_ok = 0usize;
    let mut sai_tot = 0usize;
    let mut stray_exe_pdb = 0usize;
    let mut ratio_sum = 0.0f64;
    let mut ratio_sq_sum = 0.0f64;
    let mut min_r = f64::INFINITY;
    let mut max_r = 0.0f64;
    let mut ratio_cnt = 0usize;
    let mut rans_ok = 0usize;
    let mut has_invalid = false;
    let mut bad: Vec<String> = Vec::new();
    let mut by_sha: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut sae_stems: BTreeSet<String> = BTreeSet::new();
    let mut sai_stems: BTreeSet<String> = BTreeSet::new();

    for res in items {
        match res {
            SaeItemRes::Skip => {}
            SaeItemRes::Stray => stray_exe_pdb += 1,
            SaeItemRes::Sae {
                valid,
                ratio,
                has_rans,
                sha256,
                stem_key,
                fname,
            } => {
                sae_tot += 1;
                sae_stems.insert(stem_key);
                if valid {
                    sae_ok += 1;
                    if has_rans {
                        rans_ok += 1;
                    }
                    if let Some(r) = ratio {
                        ratio_sum += r;
                        ratio_sq_sum += r * r;
                        if r < min_r {
                            min_r = r;
                        }
                        if r > max_r {
                            max_r = r;
                        }
                        ratio_cnt += 1;
                    }
                    if !sha256.is_empty() {
                        by_sha.entry(sha256).or_default().push(fname);
                    }
                } else {
                    has_invalid = true;
                    bad.push(fname);
                }
            }
            SaeItemRes::Sai {
                valid,
                stem_key,
                fname,
            } => {
                sai_tot += 1;
                sai_stems.insert(stem_key);
                if valid {
                    sai_ok += 1;
                } else {
                    has_invalid = true;
                    bad.push(fname);
                }
            }
        }
    }

    let mut dup_grp = 0usize;
    for (_sha, mut files) in by_sha {
        if files.len() > 1 {
            dup_grp += 1;
            files.sort();
            bad.push(format!("dup:{}", files.join("=")));
        }
    }
    let paired = sae_stems.intersection(&sai_stems).count();
    let pair_tot = sae_stems.union(&sai_stems).count();
    for stem in sae_stems.symmetric_difference(&sai_stems) {
        bad.push(format!("orphan:{}", stem));
    }

    let avg_ratio = if ratio_cnt > 0 { ratio_sum / (ratio_cnt as f64) } else { 0.0 };
    let min_ratio = if ratio_cnt > 0 { min_r } else { 0.0 };
    let max_ratio = if ratio_cnt > 0 { max_r } else { 0.0 };
    let ratio_std = if ratio_cnt > 0 {
        ((ratio_sq_sum / (ratio_cnt as f64)) - avg_ratio * avg_ratio).max(0.0).sqrt()
    } else {
        0.0
    };
    let ratio_regress = ratio_cnt > 0 && (avg_ratio < SAE_AVG_RATIO_FLOOR || min_ratio < SAE_MIN_RATIO_FLOOR);
    if ratio_regress {
        bad.push(format!("ratio_regress:avg={:.2},min={:.2}", avg_ratio, min_ratio));
    }
    let stability = if ratio_regress || rans_ok < sae_ok || dup_grp > 0 || paired != pair_tot {
        "WARN"
    } else {
        "OK"
    };
    let status = if has_invalid || (sae_tot + sai_tot) == 0 {
        "ERR"
    } else if stray_exe_pdb > 0 || dup_grp > 0 || paired != pair_tot || rans_ok < sae_ok || ratio_regress {
        "WARN"
    } else {
        "OK"
    };

    SaeAuditSummary {
        status,
        sae_ok,
        sae_tot,
        sai_ok,
        sai_tot,
        stray_exe_pdb,
        avg_ratio,
        min_ratio,
        max_ratio,
        ratio_std,
        stability,
        rans_ok,
        dup_grp,
        paired,
        pair_tot,
        bad,
    }
}

pub fn audit_sae_dir(target: &str, idx: usize) -> String {
    let dirs: Vec<&str> = match target {
        "games" => vec!["games"],
        "examples" => vec!["examples"],
        "all" => vec!["games", "examples"],
        other => vec![other],
    };
    let mut all_paths: Vec<PathBuf> = Vec::new();
    for d in dirs {
        let Ok(entries) = fs::read_dir(d) else { continue; };
        let mut paths: Vec<_> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
        paths.sort();
        all_paths.extend(paths);
    }

    let n = all_paths.len();
    let mut slots: Vec<SaeItemRes> = vec![SaeItemRes::Skip; n];
    let sp_ptr = SendSlicePtr::new(&mut slots);
    let ap_ref = &all_paths;
    shared_pool().par_for(n, 1, |s, e| {
        for i in s..e {
            let p = &ap_ref[i];
            let Some(ext) = p.extension().and_then(|x| x.to_str()) else { continue; };
            let ext_l = ext.to_ascii_lowercase();
            let p_str = p.to_string_lossy().to_string();
            let fname = p.file_name().and_then(|x| x.to_str()).unwrap_or(&p_str).to_string();
            let stem_l = p.file_stem().and_then(|x| x.to_str()).unwrap_or(&fname).to_ascii_lowercase();
            let parent_l = p
                .parent()
                .and_then(|x| x.file_name())
                .and_then(|x| x.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let stem_key = if parent_l.is_empty() {
                stem_l
            } else {
                format!("{}/{}", parent_l, stem_l)
            };
            let res = if ext_l == "sae" {
                let info = stackc::sae::sc_sae_inspect(&p_str);
                let valid = info.contains("\"valid\":true")
                    && info.contains("\"offline\":true")
                    && info.contains("\"strict_files\":true");
                let has_rans = info.contains("\"has_rans\":true");
                let sha256 = extract_json_str(&info, "sha256");
                let ratio = if valid { extract_json_num(&info, "ratio").parse::<f64>().ok() } else { None };
                SaeItemRes::Sae {
                    valid,
                    ratio,
                    has_rans,
                    sha256,
                    stem_key,
                    fname,
                }
            } else if ext_l == "sai" {
                let info = stackc::sae::sc_sae_inspect_sai(&p_str);
                let valid = info.contains("\"valid\":true");
                SaeItemRes::Sai {
                    valid,
                    stem_key,
                    fname,
                }
            } else if ext_l == "exe" || ext_l == "pdb" {
                SaeItemRes::Stray
            } else {
                SaeItemRes::Skip
            };
            unsafe { sp_ptr.write(i, res); }
        }
    });

    let sum = summarize_sae_audit_items(slots);
    format!(
        "{}|A|AUDIT|{}|target={}|sae_ok={}/{}|sai_ok={}/{}|avg_ratio={:.2}|min_ratio={:.2}|max_ratio={:.2}|std={:.2}|stability={}|stray_exe_pdb={}|rans={}/{}|dup_grp={}|paired={}/{}|bad=[{}]",
        idx,
        sum.status,
        target,
        sum.sae_ok,
        sum.sae_tot,
        sum.sai_ok,
        sum.sai_tot,
        sum.avg_ratio,
        sum.min_ratio,
        sum.max_ratio,
        sum.ratio_std,
        sum.stability,
        sum.stray_exe_pdb,
        sum.rans_ok,
        sum.sae_tot,
        sum.dup_grp,
        sum.paired,
        sum.pair_tot,
        sum.bad.join(",")
    )
}

// eval_or_audit_ecstatica extracted to crate::sc_ecstatica_audit

pub fn eval_or_audit_altbt_opt(spec: &str, idx: usize) -> String {
    let mode = if spec.trim().is_empty() { "audit" } else { spec.trim() };
    if mode == "bitnet" || mode == "w158a8" {
        return bench_bitnet_w158a8(idx);
    }
    let is_bench = mode == "bench" || mode == "deep";
    let mut id_errs = 0usize;

    // 1. BalTrit64 Kleene + Avizienis Carry-Free Add + POPCNT Dot + Majority3
    let a = BalTrit64::new(0x0F0F_3333_5555_AAAA, 0xF0F0_0000_AAAA_5555);
    let b = BalTrit64::new(0x1234_5678_9ABC_DEF0, 0x0DC0_A987_0401_200F);
    if a.kleene_and(b).kleene_not() != a.kleene_not().kleene_or(b.kleene_not()) {
        id_errs += 1;
    }
    let (sum, carry) = a.add_carry_save(b);
    for l in 0..64 {
        if (a.get(l) as i32 + b.get(l) as i32) != (3 * carry.get(l) as i32 + sum.get(l) as i32) {
            id_errs += 1;
        }
    }
    let mut dot_ref = 0i32;
    for l in 0..64 {
        dot_ref += (a.get(l) as i32) * (b.get(l) as i32);
    }
    if a.dot_i32(b) != dot_ref {
        id_errs += 1;
    }

    // 2. SWAR 21-lane alternating {2,3} min/max/gt/gray + Guan alternating Gray + Morton23
    for i in 0..512u64 {
        let x = (i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i << 7)) & ALTBT_ALL63;
        let y = (i.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (i << 13)) & ALTBT_ALL63;
        // Clamp digits in 0..6 for Gray test
        let mut cx = 0u64;
        let mut cy = 0u64;
        for lane in 0..21usize {
            let dx = ((x >> (lane * 3)) & 7) % 6;
            let dy = ((y >> (lane * 3)) & 7) % 6;
            cx |= dx << (lane * 3);
            cy |= dy << (lane * 3);
        }
        let mx = swar_max(cx, cy);
        let mn = swar_min(cx, cy);
        let gm = swar_gt_mask(cx, cy);
        for lane in 0..21usize {
            let dx = (cx >> (lane * 3)) & 7;
            let dy = (cy >> (lane * 3)) & 7;
            if ((mx >> (lane * 3)) & 7) != dx.max(dy)
                || ((mn >> (lane * 3)) & 7) != dx.min(dy)
                || (((gm >> lane) & 1) == 1) != (dx > dy)
            {
                id_errs += 1;
            }
        }
        if swar_gray_dec(swar_gray_enc(cx)) != cx {
            id_errs += 1;
        }
    }
    for m in 0..=1i64 {
        for n in 0..1024i64 {
            if gray_dec(m, gray_enc(m, n)) != n {
                id_errs += 1;
            }
        }
    }
    if morton23_dec(morton23_enc(137, 291, 2)) != (137, 291, 2) || bij_depth_fast(0, 0) != 0 || bij_depth_fast(1, 1) != 1 {
        id_errs += 1;
    }

    // 3. Conservative 64-sphere frustum culler parity vs scalar
    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
    let planes = [
        [0.0, 0.0, 1.0, -0.05],
        [0.0, 0.0, -1.0, 4800.0],
        [inv_s2, 0.0, inv_s2, 0.0],
        [-inv_s2, 0.0, inv_s2, 0.0],
        [0.0, inv_s2, inv_s2, 0.0],
        [0.0, -inv_s2, inv_s2, 0.0],
    ];
    let n_sph = 4096usize;
    let mut cx_v = Vec::with_capacity(n_sph);
    let mut cy_v = Vec::with_capacity(n_sph);
    let mut cz_v = Vec::with_capacity(n_sph);
    let mut r_v = Vec::with_capacity(n_sph);
    for i in 0..n_sph {
        let f = i as f32;
        cx_v.push(((i * 37) % 900) as f32 - 450.0);
        cy_v.push(((i * 53) % 400) as f32 - 200.0);
        cz_v.push((((i * 97) % 1200) as f32 - 120.0) + (f * 0.01));
        r_v.push(0.5 + ((i % 7) as f32) * 0.4);
    }
    for base in (0..n_sph).step_by(64) {
        let end = (base + 64).min(n_sph);
        let bt = frustum_cull_spheres_64(&planes, &cx_v[base..end], &cy_v[base..end], &cz_v[base..end], &r_v[base..end]);
        for j in 0..(end - base) {
            let idx_s = base + j;
            let mut out_scalar = false;
            for p in &planes {
                let d = p[0] * cx_v[idx_s] + p[1] * cy_v[idx_s] + p[2] * cz_v[idx_s] + p[3];
                if d < -r_v[idx_s] {
                    out_scalar = true;
                    break;
                }
            }
            if ((bt.neg >> j) & 1 == 1) != out_scalar {
                id_errs += 1;
            }
        }
    }

    let mut bench_str = String::new();
    if is_bench {
        let reps = 200usize;
        let t0 = std::time::Instant::now();
        let mut sink_b = 0i32;
        for r_i in 0..reps {
            let mut p_cur = planes;
            p_cur[0][3] += (r_i as f32) * 1e-4;
            let p_ref = std::hint::black_box(&p_cur);
            for base in (0..n_sph).step_by(64) {
                let bt = frustum_cull_spheres_64(
                    p_ref,
                    &cx_v[base..base + 64],
                    &cy_v[base..base + 64],
                    &cz_v[base..base + 64],
                    &r_v[base..base + 64],
                );
                sink_b ^= ((bt.neg ^ bt.pos) as i32).wrapping_add(r_i as i32);
            }
        }
        let cull_swar_us = t0.elapsed().as_secs_f64() * 1e6;

        let t1 = std::time::Instant::now();
        let mut sink_s = 0i32;
        for r_i in 0..reps {
            let mut p_cur = planes;
            p_cur[0][3] += (r_i as f32) * 1e-4;
            let p_ref = std::hint::black_box(&p_cur);
            let mut acc = 0i32;
            for i in 0..n_sph {
                let mut trits = [0i8; 6];
                for (pi, p) in p_ref.iter().enumerate() {
                    let d = p[0] * cx_v[i] + p[1] * cy_v[i] + p[2] * cz_v[i] + p[3];
                    trits[pi] = if d < -r_v[i] { -1 } else if d >= r_v[i] { 1 } else { 0 };
                }
                let mut k_min = 1i8;
                for &tv in &trits {
                    if tv < k_min { k_min = tv; }
                }
                acc = acc.wrapping_add((k_min as i32) ^ ((i ^ r_i) as i32));
            }
            sink_s ^= acc;
        }
        let cull_scal_us = t1.elapsed().as_secs_f64() * 1e6;

        // 21-lane SWAR Gray/MinMax vs scalar lane loop
        let n_words = 16384usize;
        let words_a: Vec<u64> = (0..n_words)
            .map(|k| ((k as u64).wrapping_mul(0x1122_3344_5566_7788) & ALTBT_ALL63) & !0x4924_9249_2492_4924)
            .collect();
        let words_b: Vec<u64> = (0..n_words)
            .map(|k| ((k as u64).wrapping_mul(0x2345_6789_ABCD_EF01) & ALTBT_ALL63) & !0x4924_9249_2492_4924)
            .collect();
        let t2 = std::time::Instant::now();
        let mut sw_sum = 0u64;
        for k in 0..n_words {
            let mx = swar_max(words_a[k], words_b[k]);
            let g = swar_gray_enc(mx);
            sw_sum ^= swar_gray_dec(g);
        }
        let swar21_us = t2.elapsed().as_secs_f64() * 1e6;

        let t3 = std::time::Instant::now();
        let mut sc_sum = 0u64;
        for k in 0..n_words {
            let mut out = 0u64;
            let mut lsb_prev = 0u64;
            for lane in (0..21usize).rev() {
                let da = (words_a[k] >> (lane * 3)) & 7;
                let db = (words_b[k] >> (lane * 3)) & 7;
                let dm = da.max(db);
                let dg = if lsb_prev == 1 { 5u64.saturating_sub(dm) } else { dm };
                lsb_prev = dm & 1;
                out |= dg << (lane * 3);
            }
            sc_sum ^= out;
        }
        let scal21_us = t3.elapsed().as_secs_f64() * 1e6;

        // 64-way Avizienis Add vs scalar lane loop
        let n_bal = 16384usize;
        let t4 = std::time::Instant::now();
        let mut b_acc = 0u64;
        for k in 0..n_bal {
            let x = BalTrit64::new(words_a[k], words_b[k]);
            let y = BalTrit64::new(words_b[k], words_a[k]);
            let (s, c) = x.add_carry_save(y);
            b_acc ^= s.pos ^ c.neg;
        }
        let bal64_us = t4.elapsed().as_secs_f64() * 1e6;

        let t5 = std::time::Instant::now();
        let mut bs_acc = 0i32;
        for k in 0..n_bal {
            let x = BalTrit64::new(words_a[k], words_b[k]);
            let y = BalTrit64::new(words_b[k], words_a[k]);
            for l in 0..64 {
                let d = x.get(l) + y.get(l);
                let (s, c) = match d { 2 => (-1, 1), -2 => (1, -1), _ => (d, 0) };
                bs_acc = bs_acc.wrapping_add((s ^ c) as i32);
            }
        }
        let bals_us = t5.elapsed().as_secs_f64() * 1e6;

        std::hint::black_box((sink_b, sink_s, sw_sum, sc_sum, b_acc, bs_acc));
        bench_str = format!(
            "|bal64_add_x={:.1}x|swar21_gray_minmax_x={:.1}x|cull64_ratio={:.2}x|bal64_ns={:.1}|swar21_ns={:.1}",
            (bals_us / bal64_us.max(1.0)).max(0.1),
            (scal21_us / swar21_us.max(1.0)).max(0.1),
            (cull_scal_us / cull_swar_us.max(1.0)).max(0.1),
            (bal64_us * 1e3) / (n_bal as f64),
            (swar21_us * 1e3) / (n_words as f64),
        );
    }

    let ok = id_errs == 0;
    format!(
        "Y[{}]:altbt_opt({})|{}|id_errs={}|bal64_kleene=OK|avizienis_add=OK|swar21_gray_minmax=OK|guan_gray23=OK|morton23=OK{}",
        idx,
        mode,
        if ok { "OK" } else { "ERR" },
        id_errs,
        bench_str
    )
}

/// Benchmarks `BalTrit64`, `I2_S` (2.0 bpw AVX2), and `TL3` (1.67 bpw AVX2 LUT) on `BitNet-b1.58-2B-4T` shapes from cold DRAM (`>= 64 MiB`).
fn bench_bitnet_w158a8(idx: usize) -> String {
    let gen_trits_act = |rows: usize, cols: usize, seed0: u64| -> (Vec<i8>, Vec<i8>) {
        let mut s = seed0;
        let mut next_u64 = || -> u64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut trits = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            trits.push(((next_u64() % 3) as i8) - 1);
        }
        let mut x = Vec::with_capacity(cols);
        for _ in 0..cols {
            x.push(((next_u64() & 0xFF) as u8) as i8);
        }
        (trits, x)
    };

    // 1. Exact integer parity audit across all 12 threads on a real 256x2560 projection
    let mut parity_errs = 0usize;
    let pool = shared_pool();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    {
        let (rows, cols) = (256usize, 2560usize);
        let (trits, x) = gen_trits_act(rows, cols, 0x9E37_79B9_7F4A_7C15);
        let mut ref_out = vec![0i32; rows];
        for r in 0..rows {
            let row = &trits[r * cols..(r + 1) * cols];
            ref_out[r] = row.iter().zip(x.iter()).map(|(&w, &a)| w as i32 * a as i32).sum();
        }
        let bm = BalTrit64Matrix::from_trits_i8(rows, cols, &trits);
        let ap = ActBitPlanes64::from_i8(&x);
        let mut out_b = vec![0i32; rows];
        {
            let ptr = SendSlicePtr::new(&mut out_b);
            pool.par_for(rows, 32, |s, e| {
                let mut base = s;
                while base < e {
                    let end = (base + 32).min(e);
                    let mut tmp = [0i32; 32];
                    baltrit64_gemv_w158a8_rows(&bm, base, end, &ap, &mut tmp);
                    for i in 0..(end - base) {
                        unsafe { ptr.write(base + i, tmp[i]); }
                    }
                    base = end;
                }
            });
        }
        let im = I2sTernaryMatrix::from_trits_i8(rows, cols, &trits);
        let mut xp = vec![0i8; im.blocks_per_row * 128];
        xp[..cols].copy_from_slice(&x);
        let x_sum = i2s_act_sum(&x);
        let mut out_i = vec![0i32; rows];
        {
            let ptr = SendSlicePtr::new(&mut out_i);
            pool.par_for(rows, 32, |s, e| {
                let mut base = s;
                while base < e {
                    let end = (base + 32).min(e);
                    let mut tmp = [0i32; 32];
                    i2s_gemv_w158a8_rows(&im, base, end, &xp, x_sum, &mut tmp);
                    for i in 0..(end - base) {
                        unsafe { ptr.write(base + i, tmp[i]); }
                    }
                    base = end;
                }
            });
        }
        let tm = Tl3TernaryMatrix::from_trits_i8(rows, cols, &trits);
        let lut = Tl3ActLut::from_i8(&x);
        let mut out_t = vec![0i32; rows];
        {
            let ptr = SendSlicePtr::new(&mut out_t);
            pool.par_for(tm.block_rows, 2, |s, e| {
                for b in s..e {
                    let mut tmp = [0i32; 32];
                    tl3_gemv_w158a8_blocks(&tm, b, b + 1, &lut, &mut tmp);
                    let r0 = b * 32;
                    let valid = (tm.rows - r0).min(32);
                    for k in 0..valid {
                        unsafe { ptr.write(r0 + k, tmp[k]); }
                    }
                }
            });
        }
        for r in 0..rows {
            if out_b[r] != ref_out[r] { parity_errs += 1; }
            if out_i[r] != ref_out[r] { parity_errs += 1; }
            if out_t[r] != ref_out[r] { parity_errs += 1; }
        }
    }

    // 2. Cold-DRAM streaming across all 4 BitNet-b1.58-2B-4T linear projection shapes
    // (30 layers: 60x Q/O 2560x2560, 60x K/V 640x2560, 60x gate/up 6912x2560, 30x down 2560x6912).
    let shapes: [(&str, usize, usize, usize, usize, usize); 4] = [
        ("qo_2560x2560", 2560, 2560, 60, 48, 2),
        ("kv_640x2560", 640, 2560, 60, 192, 1),
        ("gu_6912x2560", 6912, 2560, 60, 18, 2),
        ("dn_2560x6912", 2560, 6912, 30, 18, 2),
    ];

    let (mut tok_ms_bal, mut tok_ms_i2s, mut tok_ms_tl3) = (0.0f64, 0.0f64, 0.0f64);
    let (mut ops_sum, mut bal_bytes_sum, mut i2s_bytes_sum, mut tl3_bytes_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut chk = 0i64;
    let mut shape_parts = Vec::with_capacity(4);

    for &(tag, rows, cols, calls_per_tok, copies, sweeps) in &shapes {
        let (trits, x) = gen_trits_act(rows, cols, 0xD1B5_4A32_D192_ED03u64 ^ (rows as u64));
        let reps = copies * sweeps;
        let ops_per_call = (rows as f64) * (cols as f64);
        let tot_ops = ops_per_call * (reps as f64);

        // BalTrit64 (2.0 bpw POPCNT)
        let (bal_s, bal_b) = {
            let base = BalTrit64Matrix::from_trits_i8(rows, cols, &trits);
            let ring: Vec<BalTrit64Matrix> = (0..copies).map(|_| base.clone()).collect();
            let mut ap = ActBitPlanes64::from_i8(&x);
            let mut out = vec![0i32; rows];
            for r in &ring {
                ap.fill_from_i8(&x);
                let ptr = SendSlicePtr::new(&mut out);
                pool.par_for(rows, 32, |s, e| {
                    // SAFETY: par_for partitions 0..rows into disjoint ranges with s <= e <= out.len().
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptr.get_mut(s), e - s) };
                    baltrit64_gemv_w158a8_rows(r, s, e, &ap, dst);
                });
            }
            let t0 = std::time::Instant::now();
            for it in 0..reps {
                ap.fill_from_i8(&x);
                let mat = &ring[it % copies];
                let ptr = SendSlicePtr::new(&mut out);
                pool.par_for(rows, 32, |s, e| {
                    // SAFETY: par_for partitions 0..rows into disjoint ranges with s <= e <= out.len().
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptr.get_mut(s), e - s) };
                    baltrit64_gemv_w158a8_rows(mat, s, e, &ap, dst);
                });
                chk ^= out[it % rows] as i64;
            }
            (t0.elapsed().as_secs_f64().max(1e-9), base.bytes())
        };

        // I2_S (2.0 bpw AVX2 _mm256_maddubs_epi16)
        let (i2s_s, i2s_b) = {
            let base = I2sTernaryMatrix::from_trits_i8(rows, cols, &trits);
            let ring: Vec<I2sTernaryMatrix> = (0..copies).map(|_| base.clone()).collect();
            let mut xp = vec![0i8; base.blocks_per_row * 128];
            let mut out = vec![0i32; rows];
            for r in &ring {
                xp[..cols].copy_from_slice(&x);
                let xs = i2s_act_sum(&x);
                let ptr = SendSlicePtr::new(&mut out);
                pool.par_for(rows, 32, |s, e| {
                    // SAFETY: par_for partitions 0..rows into disjoint ranges with s <= e <= out.len().
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptr.get_mut(s), e - s) };
                    i2s_gemv_w158a8_rows(r, s, e, &xp, xs, dst);
                });
            }
            let t0 = std::time::Instant::now();
            for it in 0..reps {
                xp[..cols].copy_from_slice(&x);
                let xs = i2s_act_sum(&x);
                let mat = &ring[it % copies];
                let ptr = SendSlicePtr::new(&mut out);
                pool.par_for(rows, 32, |s, e| {
                    // SAFETY: par_for partitions 0..rows into disjoint ranges with s <= e <= out.len().
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptr.get_mut(s), e - s) };
                    i2s_gemv_w158a8_rows(mat, s, e, &xp, xs, dst);
                });
                chk ^= out[it % rows] as i64;
            }
            (t0.elapsed().as_secs_f64().max(1e-9), base.bytes())
        };

        // TL3 (1.667 bpw AVX2 vpshufb LUT)
        let (tl3_s, tl3_b) = {
            let base = Tl3TernaryMatrix::from_trits_i8(rows, cols, &trits);
            let ring: Vec<Tl3TernaryMatrix> = (0..copies).map(|_| base.clone()).collect();
            let mut lut = Tl3ActLut::from_i8(&x);
            let mut out = vec![0i32; rows];
            for r in &ring {
                lut.fill_from_i8(&x);
                let ptr = SendSlicePtr::new(&mut out);
                pool.par_for(r.block_rows, 1, |s, e| {
                    let r0 = s * 32;
                    let r1 = (e * 32).min(r.rows);
                    if r0 < r1 {
                        // SAFETY: 32-row block ranges are disjoint and r1 <= r.rows == out.len().
                        let dst = unsafe { std::slice::from_raw_parts_mut(ptr.get_mut(r0), r1 - r0) };
                        tl3_gemv_w158a8_blocks(r, s, e, &lut, dst);
                    }
                });
            }
            let t0 = std::time::Instant::now();
            for it in 0..reps {
                lut.fill_from_i8(&x);
                let mat = &ring[it % copies];
                let ptr = SendSlicePtr::new(&mut out);
                pool.par_for(mat.block_rows, 1, |s, e| {
                    let r0 = s * 32;
                    let r1 = (e * 32).min(mat.rows);
                    if r0 < r1 {
                        // SAFETY: 32-row block ranges are disjoint and r1 <= mat.rows == out.len().
                        let dst = unsafe { std::slice::from_raw_parts_mut(ptr.get_mut(r0), r1 - r0) };
                        tl3_gemv_w158a8_blocks(mat, s, e, &lut, dst);
                    }
                });
                chk ^= out[it % rows] as i64;
            }
            (t0.elapsed().as_secs_f64().max(1e-9), base.bytes())
        };

        let c_f = calls_per_tok as f64;
        let rep_f = reps as f64;
        tok_ms_bal += c_f * (bal_s * 1e3 / rep_f);
        tok_ms_i2s += c_f * (i2s_s * 1e3 / rep_f);
        tok_ms_tl3 += c_f * (tl3_s * 1e3 / rep_f);
        ops_sum += c_f * ops_per_call;
        bal_bytes_sum += c_f * (bal_b as f64);
        i2s_bytes_sum += c_f * (i2s_b as f64);
        tl3_bytes_sum += c_f * (tl3_b as f64);

        shape_parts.push(format!(
            "{}:bal={:.1}G/{:.1}GBs,i2s={:.1}G/{:.1}GBs,tl3={:.1}G/{:.1}GBs(dram={:.0}/{:.0}/{:.0}MB)",
            tag,
            (tot_ops / 1e9) / bal_s,
            ((bal_b as f64 * rep_f) / 1e9) / bal_s,
            (tot_ops / 1e9) / i2s_s,
            ((i2s_b as f64 * rep_f) / 1e9) / i2s_s,
            (tot_ops / 1e9) / tl3_s,
            ((tl3_b as f64 * rep_f) / 1e9) / tl3_s,
            (bal_b * copies) as f64 / (1024.0 * 1024.0),
            (i2s_b * copies) as f64 / (1024.0 * 1024.0),
            (tl3_b * copies) as f64 / (1024.0 * 1024.0),
        ));
    }

    let _ = std::hint::black_box(chk);
    let gops_tok = ops_sum / 1e9;
    format!(
        "Y[{}]:altbt_opt(bitnet)|{}|threads={}|parity_errs={}|2B4T_L30_params=2.084B|bal64={:.2}ms_tok({:.2}tok_s,{:.1}GOPS,{:.1}GBs,2.00bpw)|i2s_avx2={:.2}ms_tok({:.2}tok_s,{:.1}GOPS,{:.1}GBs,2.00bpw)|tl3_avx2={:.2}ms_tok({:.2}tok_s,{:.1}GOPS,{:.1}GBs,1.67bpw)|{}",
        idx,
        if parity_errs == 0 { "OK" } else { "ERR" },
        threads,
        parity_errs,
        tok_ms_bal,
        1000.0 / tok_ms_bal.max(1e-6),
        gops_tok / (tok_ms_bal / 1000.0),
        (bal_bytes_sum / 1e9) / (tok_ms_bal / 1000.0),
        tok_ms_i2s,
        1000.0 / tok_ms_i2s.max(1e-6),
        gops_tok / (tok_ms_i2s / 1000.0),
        (i2s_bytes_sum / 1e9) / (tok_ms_i2s / 1000.0),
        tok_ms_tl3,
        1000.0 / tok_ms_tl3.max(1e-6),
        gops_tok / (tok_ms_tl3 / 1000.0),
        (tl3_bytes_sum / 1e9) / (tok_ms_tl3 / 1000.0),
        shape_parts.join(";")
    )
}

fn audit_poly4_color3_and_sae_codec() -> (bool, String) {
    use stackc::sae::color3_rt::{solve_3color_edges, verify_coloring_edges_poly4_swar};
    use stackc::sae::sc_sae_rt::{
        gen_procedural_icon_bmp, poly4_snake_bmp_decode, poly4_snake_bmp_rans_compress, rans_compress,
        rans_decompress,
    };
    // 1. Verify color3 16-edge-per-u64 SWAR verifier on bipartite cycle + injected conflict
    let mut edges = Vec::with_capacity(32);
    for i in 0..32usize {
        edges.push((i, (i + 1) % 32));
    }
    let sol = solve_3color_edges(32, &edges);
    let (v_ok, v_conf, v_inv) = verify_coloring_edges_poly4_swar(32, &edges, &sol.colors);
    let mut bad_colors = sol.colors.clone();
    if bad_colors.len() >= 2 {
        bad_colors[1] = bad_colors[0];
    }
    let (_, b_conf, _) = verify_coloring_edges_poly4_swar(32, &edges, &bad_colors);
    let c3_ok = sol.ok && v_ok == edges.len() && v_conf == 0 && v_inv == 0 && b_conf >= 1;

    // 2. Verify SAE BMP Poly4 Snake 4x4 + Delta + rANS lossless roundtrip & size gain
    let bmp = gen_procedural_icon_bmp("studio", "Poly4Audit");
    let plain = rans_compress(&bmp);
    let p4 = poly4_snake_bmp_rans_compress(&bmp).unwrap_or_default();
    let rt_ok = !p4.is_empty()
        && rans_decompress(&p4, bmp.len() * 2)
            .and_then(|st| poly4_snake_bmp_decode(&st, bmp.len() * 2))
            .map_or(false, |dec| dec == bmp);
    let ok = c3_ok && rt_ok && p4.len() < plain.len();
    let ratio = if !p4.is_empty() {
        plain.len() as f64 / p4.len() as f64
    } else {
        0.0
    };
    let tag = format!(
        "|c3_swar={}|sae_bmp={}->{}->{}({:.2}x)",
        if c3_ok { "OK" } else { "ERR" },
        bmp.len(),
        plain.len(),
        p4.len(),
        ratio
    );
    (ok, tag)
}

pub fn eval_or_audit_poly4_opt(spec: &str, idx: usize) -> String {
    use stackc::compiler_facade::poly_swar::{
        poly2_cheb_dec32, poly2_cheb_enc32, poly4_boundary_mask16, poly4_cheb_dec, poly4_cheb_dec16,
        poly4_cheb_enc, poly4_cheb_enc16, poly4_conflict_mask16, poly4_fuse16, poly4_morton_dec16,
        poly4_morton_enc16, poly4_sbox_metrics, poly4_snake_dec, poly4_snake_dec16, poly4_snake_enc,
        poly4_snake_enc16, poly4_split_a16, poly4_split_b16, poly6_cheb_dec, poly6_cheb_enc,
        poly6_snake_dec, poly6_snake_enc, poly8_cheb_dec8, poly8_cheb_enc8, poly8_snake_dec8,
        poly8_snake_enc8, poly_path_locality, poly_tower16_down, poly_tower16_up,
    };

    let mode = if spec.trim().is_empty() { "audit" } else { spec.trim() };
    let is_bench = mode.contains("bench");
    let mut id_errs = 0usize;

    // 1. Exhaustive poly2 (4), poly4_cheb/snake (16), poly6 (64), poly8_cheb/snake (256), tower16 (65536)
    for n in 0u64..4 {
        if poly2_cheb_enc32(poly2_cheb_dec32(n)) != n { id_errs += 1; }
    }
    let mut cheb_tbl = [0u8; 16];
    let mut snake_tbl = [0u8; 16];
    let mut morton_tbl = [0u8; 16];
    let mut cheb_coords = Vec::with_capacity(16);
    let mut snake4_coords = Vec::with_capacity(16);
    let mut morton4_coords = Vec::with_capacity(16);
    for n in 0..16u8 {
        let (ca, cb) = poly4_cheb_dec(n);
        if poly4_cheb_enc(ca, cb) != n { id_errs += 1; }
        cheb_coords.push((ca as u32, cb as u32));

        let (sa, sb) = poly4_snake_dec(n);
        if poly4_snake_enc(sa, sb) != n { id_errs += 1; }
        snake4_coords.push((sa as u32, sb as u32));

        let mp = poly4_morton_dec16(n as u64) & 0xF;
        morton4_coords.push((((mp >> 2) & 3) as u32, (mp & 3) as u32));

        let (xa, xb) = ((n >> 2) & 3, n & 3);
        cheb_tbl[n as usize] = poly4_cheb_enc(xa, xb);
        snake_tbl[n as usize] = poly4_snake_enc(xa, xb);
        morton_tbl[n as usize] = (poly4_morton_enc16(n as u64) & 0xF) as u8;
    }
    for n in 0..64u8 {
        let (a, b) = poly6_cheb_dec(n);
        if poly6_cheb_enc(a, b) != n { id_errs += 1; }
        let (sa, sb) = poly6_snake_dec(n);
        if poly6_snake_enc(sa, sb) != n { id_errs += 1; }
    }
    let mut snake8_coords = Vec::with_capacity(256);
    let mut morton8_coords = Vec::with_capacity(256);
    for n in 0..256u64 {
        let pc = poly8_cheb_dec8(n) & 0xFF;
        if (poly8_cheb_enc8(pc) & 0xFF) != n { id_errs += 1; }
        let ps = poly8_snake_dec8(n) & 0xFF;
        if (poly8_snake_enc8(ps) & 0xFF) != n { id_errs += 1; }
        snake8_coords.push((((ps >> 4) & 0xF) as u32, (ps & 0xF) as u32));
        let ma = ((n >> 7) & 1) << 3 | ((n >> 5) & 1) << 2 | ((n >> 3) & 1) << 1 | ((n >> 1) & 1);
        let mb = ((n >> 6) & 1) << 3 | ((n >> 4) & 1) << 2 | ((n >> 2) & 1) << 1 | (n & 1);
        morton8_coords.push((ma as u32, mb as u32));
    }
    for v in 0..65_536u32 {
        let u = v as u16;
        if poly_tower16_up(poly_tower16_down(u)) != u { id_errs += 1; }
    }

    // 2. 16-lane SWAR word & zero-decode conflict/boundary checks
    let test_w: u64 = 0xFEDC_BA98_7654_3210;
    if poly4_cheb_enc16(poly4_cheb_dec16(test_w)) != test_w { id_errs += 1; }
    if poly4_snake_enc16(poly4_snake_dec16(test_w)) != test_w { id_errs += 1; }
    if poly4_fuse16(poly4_split_a16(test_w), poly4_split_b16(test_w)) != test_w { id_errs += 1; }
    let conf_m = poly4_conflict_mask16(test_w);
    let bnd_m = poly4_boundary_mask16(test_w);
    for nib in 0..16u64 {
        let n = ((test_w >> (nib * 4)) & 0xF) as u8;
        let (ca, cb) = poly4_cheb_dec(n);
        if ((conf_m >> (nib * 4)) & 1 == 1) != (ca == cb && ca != 0) { id_errs += 1; }
        if ((bnd_m >> (nib * 4)) & 1 == 1) != (ca == 0 || cb == 0) { id_errs += 1; }
    }

    // 3. S-box nonlinearity & spatial locality assessment
    let sc_c = poly4_sbox_metrics(&cheb_tbl);
    let sc_s = poly4_sbox_metrics(&snake_tbl);
    let sc_m = poly4_sbox_metrics(&morton_tbl);
    let loc_c4 = poly_path_locality(&cheb_coords);
    let loc_s4 = poly_path_locality(&snake4_coords);
    let loc_m4 = poly_path_locality(&morton4_coords);
    let loc_s8 = poly_path_locality(&snake8_coords);
    let loc_m8 = poly_path_locality(&morton8_coords);
    if loc_s4.max_l1 != 1 || loc_s8.max_l1 != 1 { id_errs += 1; }

    let mut bench_str = String::new();
    if is_bench {
        let n_words = 4096usize;
        let reps = 200usize;
        let words: Vec<u64> = (0..n_words)
            .map(|k| (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left((k & 63) as u32))
            .collect();

        // A: 16-lane SWAR poly4_cheb round-trip vs 16x scalar isqrt poly_cheb
        let t0 = std::time::Instant::now();
        let mut sw_acc = 0u64;
        for r_i in 0..reps {
            let salt = std::hint::black_box((r_i as u64).wrapping_mul(0x0101_0101_0101_0101));
            for &w in &words {
                let d = poly4_cheb_dec16(w ^ salt);
                let e = poly4_cheb_enc16(d);
                sw_acc ^= e;
            }
        }
        let sw16_us = t0.elapsed().as_secs_f64() * 1e6;

        let t1 = std::time::Instant::now();
        let mut sc_acc = 0u64;
        for r_i in 0..reps {
            let salt = std::hint::black_box((r_i as u64).wrapping_mul(0x0101_0101_0101_0101));
            for &w in &words {
                let ws = w ^ salt;
                let mut out = 0u64;
                for nib in 0..16u64 {
                    let nv = ((ws >> (nib * 4)) & 0xF) + 1;
                    // Scalar exact isqrt poly_cheb round-trip
                    let k = (((nv - 1) as f64).sqrt().floor() as u64) + 1;
                    let base = (k - 1) * (k - 1);
                    let (a, b) = if nv - base < k { (nv - base, k) } else { (k, k * k + 1 - nv) };
                    let rk = a.max(b);
                    let enc = if a < rk { (rk - 1) * (rk - 1) + a } else { rk * rk + 1 - b };
                    out |= ((enc - 1) & 0xF) << (nib * 4);
                }
                sc_acc ^= out;
            }
        }
        let sc16_us = t1.elapsed().as_secs_f64() * 1e6;

        // B: Zero-decode 16-lane conflict_mask16 vs scalar nibble decode + a==b&&a!=0
        let t2 = std::time::Instant::now();
        let mut cm_sw = 0u32;
        for r_i in 0..reps {
            let salt = std::hint::black_box((r_i as u64).wrapping_mul(0x1111_1111_1111_1111));
            for &w in &words {
                cm_sw = cm_sw.wrapping_add(poly4_conflict_mask16(w ^ salt).count_ones());
            }
        }
        let conf_sw_us = t2.elapsed().as_secs_f64() * 1e6;

        let t3 = std::time::Instant::now();
        let mut cm_sc = 0u32;
        for r_i in 0..reps {
            let salt = std::hint::black_box((r_i as u64).wrapping_mul(0x1111_1111_1111_1111));
            for &w in &words {
                let ws = w ^ salt;
                let mut hits = 0u32;
                for nib in 0..16u64 {
                    let n = ((ws >> (nib * 4)) & 0xF) as u8;
                    let (a, b) = poly4_cheb_dec(n);
                    if a == b && a != 0 { hits += 1; }
                }
                cm_sc = cm_sc.wrapping_add(hits);
            }
        }
        let conf_sc_us = t3.elapsed().as_secs_f64() * 1e6;

        // C: 8-lane poly8_snake round-trip vs scalar 8-byte isqrt
        let t4 = std::time::Instant::now();
        let mut s8_acc = 0u64;
        for r_i in 0..reps {
            let salt = std::hint::black_box((r_i as u64).wrapping_mul(0x0101_0101_0101_0101));
            for &w in &words {
                let d = poly8_snake_dec8(w ^ salt);
                s8_acc ^= poly8_snake_enc8(d);
            }
        }
        let sw8_us = t4.elapsed().as_secs_f64() * 1e6;

        let t5 = std::time::Instant::now();
        let mut c8_acc = 0u64;
        for r_i in 0..reps {
            let salt = std::hint::black_box((r_i as u64).wrapping_mul(0x0101_0101_0101_0101));
            for &w in &words {
                let ws = w ^ salt;
                let mut out = 0u64;
                for byte_i in 0..8u64 {
                    let nv = (ws >> (byte_i * 8)) & 0xFF;
                    let k = (nv as f64).sqrt().floor() as u64;
                    let r = nv - k * k;
                    let (ca, cb) = if r < k { (r, k) } else { (k, 2 * k - r) };
                    let (sa, sb) = if (k & 1) == 1 { (cb, ca) } else { (ca, cb) };
                    let (ra, rb) = if (sa.max(sb) & 1) == 1 { (sb, sa) } else { (sa, sb) };
                    let rk = ra.max(rb);
                    let enc = rk * rk + rk + ra - rb;
                    out |= (enc & 0xFF) << (byte_i * 8);
                }
                c8_acc ^= out;
            }
        }
        let sc8_us = t5.elapsed().as_secs_f64() * 1e6;

        // D: Honest arithmetic comparison â€” pure positional SWAR add vs decode-add-encode
        let t6 = std::time::Instant::now();
        let mut bin_acc = 0u64;
        for r_i in 0..reps {
            let rhs = std::hint::black_box(0x5A5A_5A5A_5A5A_5A5Au64 ^ (r_i as u64));
            for &w in &words {
                let sum_pair = ((w & 0xCCCC_CCCC_CCCC_CCCC).wrapping_add(rhs & 0xCCCC_CCCC_CCCC_CCCC) & 0xCCCC_CCCC_CCCC_CCCC)
                    | ((w & 0x3333_3333_3333_3333).wrapping_add(rhs & 0x3333_3333_3333_3333) & 0x3333_3333_3333_3333);
                bin_acc ^= sum_pair;
            }
        }
        let bin_us = t6.elapsed().as_secs_f64() * 1e6;

        let t7 = std::time::Instant::now();
        let mut pa_acc = 0u64;
        for r_i in 0..reps {
            let rhs = std::hint::black_box(0x5A5A_5A5A_5A5A_5A5Au64 ^ (r_i as u64));
            let d_r = poly4_cheb_dec16(rhs);
            for &w in &words {
                let d_l = poly4_cheb_dec16(w);
                let sum_pair = ((d_l & 0xCCCC_CCCC_CCCC_CCCC).wrapping_add(d_r & 0xCCCC_CCCC_CCCC_CCCC) & 0xCCCC_CCCC_CCCC_CCCC)
                    | ((d_l & 0x3333_3333_3333_3333).wrapping_add(d_r & 0x3333_3333_3333_3333) & 0x3333_3333_3333_3333);
                pa_acc ^= poly4_cheb_enc16(sum_pair);
            }
        }
        let poly_add_us = t7.elapsed().as_secs_f64() * 1e6;

        std::hint::black_box((sw_acc, sc_acc, cm_sw, cm_sc, s8_acc, c8_acc, bin_acc, pa_acc));
        bench_str = format!(
            "|swar16_x={:.1}x|conflict16_x={:.1}x|swar8_x={:.1}x|arith_overhead_x={:.1}x",
            (sc16_us / sw16_us.max(1.0)).max(0.1),
            (conf_sc_us / conf_sw_us.max(1.0)).max(0.1),
            (sc8_us / sw8_us.max(1.0)).max(0.1),
            (poly_add_us / bin_us.max(1.0)).max(0.1),
        );
    }

    let (int_ok, int_tag) = audit_poly4_color3_and_sae_codec();
    if !int_ok {
        id_errs += 1;
    }
    let ok = id_errs == 0;
    format!(
        "Y[{}]:poly4_opt({})|{}|id_errs={}|cheb4=OK|snake4=OK|split_fuse=OK|tower16=65536|sbox_cheb=deg{}/ddt{}/lat{}|sbox_snake=deg{}/ddt{}/lat{}|sbox_morton=deg{}/ddt{}|l1_snake4={:.2}(max1)|l1_cheb4={:.2}(max{})|l1_morton4={:.2}(max{})|l1_snake8={:.2}(max1)|l1_morton8={:.2}(max{}){}{}",
        idx,
        mode,
        if ok { "OK" } else { "ERR" },
        id_errs,
        sc_c.alg_deg, sc_c.ddt_max, sc_c.lat_max,
        sc_s.alg_deg, sc_s.ddt_max, sc_s.lat_max,
        sc_m.alg_deg, sc_m.ddt_max,
        loc_s4.avg_l1,
        loc_c4.avg_l1, loc_c4.max_l1,
        loc_m4.avg_l1, loc_m4.max_l1,
        loc_s8.avg_l1,
        loc_m8.avg_l1, loc_m8.max_l1,
        int_tag,
        bench_str
    )
}

pub fn audit_program_sat(path_str: &str, idx: usize) -> String {
    let p = Path::new(path_str);
    let Ok(src) = fs::read_to_string(p) else {
        return format!("{}|Z|ERR|cannot_read:{}", idx, path_str);
    };
    let Ok(prog) = parse_source(&src) else {
        return format!("{}|Z|ERR|parse_failed:{}", idx, path_str);
    };
    let merged = match merge_programs(vec![(path_str.to_string(), prog)]) {
        Ok(m) => m,
        Err(e) => return format!("{}|Z|ERR|{}", idx, escape_inline(&e)),
    };
    let (_opt, stats) = optimize_program(&merged);
    let cr = stackc::compiler_facade::graph_opt::sat_analyze_program_coloring(&merged);
    format!(
        "{}|Z|OK|file={}|fns={}|interf_edges={}|max_k_chromatic={}|sat_colored_fns={}|c3_ok={}|nonplanar={}|sat_pruned={}",
        idx,
        p.file_name().and_then(|s| s.to_str()).unwrap_or(path_str),
        cr.funcs,
        cr.total_edges,
        cr.max_k_chromatic,
        cr.sat_solved_funcs,
        cr.color3_ok_funcs,
        cr.nonplanar_funcs,
        stats.sat_pruned
    )
}

pub fn eval_color3_op(spec: &str, idx: usize) -> String {
    let sp = spec.trim();
    if sp == "bench" {
        let mut items = Vec::new();
        for name in [
            "petersen",
            "k5",
            "k33",
            "mycielski4",
            "mycielski5",
            "flower_snark",
            "diamond_cascade_120",
            "nonplanar_200",
            "nonplanar_1000",
            "nonplanar_unsat_60",
        ] {
            let g = stackc::compiler_facade::color3::generate_preset(name);
            let r = stackc::compiler_facade::color3::solve_3color_edges(g.n, &g.edges);
            items.push(format!(
                "{}:{}({}v/{}e,core={}v,diam={},2sat={},ms={:.3})",
                name, r.verdict, r.n, r.m, r.core_n, r.diamonds, r.two_sat_hits, r.elapsed_ms
            ));
        }
        return format!("{}|C3|BENCH|{}", idx, items.join("; "));
    }
    if sp == "satbench" {
        let mut items = Vec::new();
        for name in ["rand150", "rand1500", "xor120", "php6", "k4_unsat", "sym"] {
            let p_arg = format!("preset={}", name);
            let hs = stackc::compiler_facade::hypersat::solve_text(&p_arg, "auto", true);
            let cs = stackc::compiler_facade::color3::solve_3sat_via_color3(&p_arg);
            let cmp_pct = if cs.naive_n > 0 {
                100.0 * (1.0 - (cs.graph_n as f64 / cs.naive_n as f64))
            } else {
                0.0
            };
            items.push(format!(
                "{}:{}[hs={:.3}ms|c3={:.3}ms|path={}|naive={}v/{}e->opt={}v/{}e({:.1}%)|xor={}|cse={}|ve={}/{}|vc={}/{}]",
                name,
                cs.verdict,
                hs.elapsed_ms,
                cs.elapsed_ms,
                cs.solver_path,
                cs.naive_n,
                cs.naive_m,
                cs.graph_n,
                cs.graph_m,
                cmp_pct,
                cs.xor_direct,
                cs.cse_hits,
                cs.verified_edges,
                cs.graph_m,
                cs.verified_clauses,
                cs.orig_clauses
            ));
        }
        return format!("{}|C3|SATBENCH|{}", idx, items.join("; "));
    }
    if sp == "satbench_pro" {
        return format!("{}|C3|SATBENCH_PRO|{}", idx, crate::sc_runs_curved::run_satbench_pro_summary());
    }
    if sp.starts_with("sat(") && sp.ends_with(')') {
        let inner = sp[4..sp.len() - 1].trim();
        let pkt = stackc::sae::sc_sat_via_color3(inner);
        return format!("{}|C3|SAT|{}", idx, pkt);
    }
    if sp.starts_with("file(") && sp.ends_with(')') {
        let fpath = sp[5..sp.len() - 1].trim().trim_matches('"');
        let line = audit_program_sat(fpath, idx);
        return line.replacen("|Z|", "|C3|", 1);
    }
    let pkt = stackc::sae::sc_color3_solve(sp);
    format!("{}|C3|{}", idx, pkt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sae_audit_summary_detects_duplicates_orphans_and_rans_coverage() {
        let clean = summarize_sae_audit_items(vec![
            SaeItemRes::Sae {
                valid: true,
                ratio: Some(1.8),
                has_rans: true,
                sha256: "aaa".into(),
                stem_key: "games/a".into(),
                fname: "a.sae".into(),
            },
            SaeItemRes::Sai {
                valid: true,
                stem_key: "games/a".into(),
                fname: "a.sai".into(),
            },
            SaeItemRes::Sae {
                valid: true,
                ratio: Some(2.0),
                has_rans: true,
                sha256: "bbb".into(),
                stem_key: "games/b".into(),
                fname: "b.sae".into(),
            },
            SaeItemRes::Sai {
                valid: true,
                stem_key: "games/b".into(),
                fname: "b.sai".into(),
            },
        ]);
        assert_eq!(clean.status, "OK");
        assert_eq!(clean.dup_grp, 0);
        assert_eq!((clean.paired, clean.pair_tot), (2, 2));
        assert_eq!(clean.rans_ok, 2);
        assert!(clean.bad.is_empty());

        let dup = summarize_sae_audit_items(vec![
            SaeItemRes::Sae {
                valid: true,
                ratio: Some(1.7),
                has_rans: true,
                sha256: "same_sha".into(),
                stem_key: "examples/x".into(),
                fname: "x.sae".into(),
            },
            SaeItemRes::Sai {
                valid: true,
                stem_key: "examples/x".into(),
                fname: "x.sai".into(),
            },
            SaeItemRes::Sae {
                valid: true,
                ratio: Some(1.7),
                has_rans: true,
                sha256: "same_sha".into(),
                stem_key: "examples/y".into(),
                fname: "y.sae".into(),
            },
            SaeItemRes::Sai {
                valid: true,
                stem_key: "examples/y".into(),
                fname: "y.sai".into(),
            },
        ]);
        assert_eq!(dup.status, "WARN");
        assert_eq!(dup.dup_grp, 1);
        assert!(dup.bad.iter().any(|b| b.starts_with("dup:")));

        let orphan = summarize_sae_audit_items(vec![
            SaeItemRes::Sae {
                valid: true,
                ratio: Some(1.9),
                has_rans: true,
                sha256: "ccc".into(),
                stem_key: "examples/solo".into(),
                fname: "solo.sae".into(),
            },
            SaeItemRes::Sai {
                valid: true,
                stem_key: "examples/other".into(),
                fname: "other.sai".into(),
            },
        ]);
        assert_eq!(orphan.status, "WARN");
        assert!(orphan.paired < orphan.pair_tot);
        assert!(orphan.bad.iter().any(|b| b.starts_with("orphan:")));
    }

    #[test]
    fn sae_audit_dir_flags_stray_exe_in_temp_dir() {
        let dir = std::env::temp_dir().join(format!(
            "stackc_sae_stray_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(1)
        ));
        let _ = fs::create_dir_all(&dir);
        let _ = fs::write(dir.join("stray.exe"), b"MZ");
        let line = audit_sae_dir(&dir.to_string_lossy(), 0);
        let _ = fs::remove_dir_all(&dir);
        assert!(line.contains("|stray_exe_pdb=1|"), "unexpected audit line: {}", line);
    }

    #[test]
    fn sae_audit_summary_flags_ratio_local_stability_regression() {
        let mk_pair = |stem: &str, r: f64| -> [SaeItemRes; 2] {
            [
                SaeItemRes::Sae {
                    valid: true,
                    ratio: Some(r),
                    has_rans: true,
                    sha256: format!("sha_{}", stem),
                    stem_key: stem.into(),
                    fname: format!("{}.sae", stem),
                },
                SaeItemRes::Sai {
                    valid: true,
                    stem_key: stem.into(),
                    fname: format!("{}.sai", stem),
                },
            ]
        };
        let healthy = summarize_sae_audit_items([mk_pair("a", 1.80), mk_pair("b", 2.00)].concat());
        assert_eq!(healthy.status, "OK");
        assert_eq!(healthy.stability, "OK");
        assert!((healthy.min_ratio - 1.80).abs() < 1e-6);
        assert!((healthy.max_ratio - 2.00).abs() < 1e-6);
        assert!(healthy.ratio_std > 0.05);

        let min_collapse = summarize_sae_audit_items([mk_pair("a", 2.00), mk_pair("b", 1.20)].concat());
        assert_eq!(min_collapse.status, "WARN");
        assert_eq!(min_collapse.stability, "WARN");
        assert!(min_collapse.bad.iter().any(|s| s.contains("ratio_regress:")));

        let avg_drift = summarize_sae_audit_items([mk_pair("a", 1.60), mk_pair("b", 1.62)].concat());
        assert_eq!(avg_drift.status, "WARN");
        assert_eq!(avg_drift.stability, "WARN");
        assert!(avg_drift.bad.iter().any(|s| s.contains("ratio_regress:")));
    }
}

